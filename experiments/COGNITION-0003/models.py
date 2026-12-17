"""Matched feature interventions and cognitive readouts for SOPHIA."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.cognition.logos import Head, Latent, Stream, ridge
from src.cognition.planning import CountTransitions
from src.cognition.reliability import CountsBatch, LatentBatch


@dataclass
class FeatureRows:
    before: np.ndarray
    after: np.ndarray
    native: np.ndarray
    actions: np.ndarray
    outcomes: np.ndarray
    lag2: np.ndarray

    def prefix(self, count):
        return FeatureRows(*(value[:count] for value in vars(self).values()))


def feature_rows(episodes, sequence, tick):
    columns = [[] for _ in range(6)]
    for ep in episodes:
        tick()
        symbols = ep["symbols"]
        values = sequence(symbols)
        columns[0].extend(p for p, _ in values[2:-1])
        columns[1].extend(p for p, _ in values[3:])
        columns[2].extend(n for _, n in values[2:-1])
        columns[3].extend(ep["actions"][2:])
        columns[4].extend(symbols[3:])
        columns[5].extend(symbols[:-3])
    return FeatureRows(*(np.asarray(column) for column in columns))


class NativeFeatures:
    def __init__(self, engine):
        self.engine = engine
        self.cache = {}

    def stream(self, symbols):
        stream = Stream(self.engine.name, self.engine.parent, self.engine.perm)
        return [stream.observe(symbol) for symbol in symbols]

    def endpoint(self, symbols):
        symbols = tuple(symbols)
        if symbols not in self.cache:
            self.cache[symbols] = self.stream(symbols)[-1]
        return self.cache[symbols]

    def intervention(self, symbols, mode, donor=None):
        recent = tuple(symbols[-3:])
        if mode == "reset_current":
            recent = recent[-1:]
        elif donor is not None:
            recent = (*donor, recent[-1])
        p, native = self.endpoint(recent)
        return p if mode == "compressed_window" else native


class Projection:
    """Training-only PCA with zero padding for a rank-deficient intervention."""

    def __init__(self, vectors, width):
        self.mean = vectors.mean(axis=0)
        _, singular, vh = np.linalg.svd(vectors - self.mean, full_matrices=False)
        rank = np.count_nonzero(singular > singular[0] * 1e-10) if singular.size else 0
        self.basis = np.zeros((width, vectors.shape[1]))
        rank = min(width, rank)
        self.basis[:rank] = vh[:rank]
        self.rank = rank

    def __call__(self, values):
        return (values - self.mean) @ self.basis.T


class Reservoir:
    """Fixed, linear recurrence over the same observation window."""

    def __init__(self, width, seed=993):
        rng = np.random.default_rng(seed)
        orthogonal, _ = np.linalg.qr(rng.standard_normal((width, width)))
        self.recurrence = 0.8 * orthogonal
        self.codes = rng.standard_normal((4, width))

    def __call__(self, observations):
        state = np.zeros(self.recurrence.shape[0])
        for obs in observations[-3:]:
            state = state @ self.recurrence + self.codes[obs]
        return state


class LinearLatent(Latent):
    def __init__(self, p, q, actions, symbols):
        self.mu = p.mean(0)
        self.sd = np.where(p.std(0) > 1e-6, p.std(0), 1.)
        before, after = self.encode(p), self.encode(q)
        self.head = [Head(before[actions == a], symbols[actions == a]) for a in (0, 1)]
        self.W = np.stack([ridge(before[symbols == s], after[symbols == s], .001)
                           for s in range(4)])


@dataclass
class Fit:
    name: str
    dynamics: object
    initializer: object
    recall_at: object
    fit_seconds: float
    width: int
    weights: int
    ood_threshold: float | None = None
    native_heads: tuple = ()
    projection_rank: int | None = None
    recall_head: object = None

    def initial(self, observations, key=0):
        return self.initializer(observations, key)

    def recall(self, observations, key=0):
        return self.recall_at(observations, key)


def fit_latent(name, rows, initializer, native_at, rank=None, quadratic=True):
    start = perf_counter()
    a, y = rows.actions, rows.outcomes
    model_type = Latent if quadratic else LinearLatent
    model = model_type(rows.before, rows.after, a, y)
    recall = Head(rows.native, rows.lag2)
    native = tuple(Head(rows.native[a == action], y[a == action]) for action in (0, 1))
    states = model.encode(rows.before)
    ood = float(np.quantile(np.linalg.norm(states, axis=-1), 0.99))
    weights = model.W.size + sum(h.W.size for h in model.head)
    return Fit(name, LatentBatch(model, quadratic), lambda h, k: model.encode(initializer(h, k)),
               lambda h, k: int(recall.probs(native_at(h, k)).argmax()),
               perf_counter() - start, states.shape[-1], weights, ood, native, rank, recall)


def fit_native(name, rows, encodings):
    def compressed(history, _):
        return encodings.endpoint(history)[0]

    def native(history, _):
        return encodings.endpoint(history[-3:])[1]

    return fit_latent(name, rows, compressed, native)


def fit_intervention(name, mode, encodings, episodes, width, seed, tick):
    donors = []
    if mode == "shuffled":
        donors = [tuple(ep["symbols"][i-2:i]) for ep in episodes for i in range(2, len(ep["symbols"]))]
    permutation = iter(np.random.default_rng(seed).permutation(len(donors)))

    def sequence(symbols):
        values = [encodings.intervention(symbols[max(0, i-2):i+1], mode,
                                         donors[next(permutation)] if donors and i >= 2 else None)
                  for i in range(len(symbols))]
        return [(value, value) for value in values]

    raw = feature_rows(episodes, sequence, tick)
    if mode == "native_uncompressed":
        initializer = lambda history, _: encodings.intervention(history, mode)
        return fit_latent(name, raw, initializer, initializer, quadratic=False)
    projection = Projection(raw.before, width)

    def initializer(history, key):
        replay_rng = np.random.default_rng([seed, key])
        donor = donors[replay_rng.integers(len(donors))] if donors else None
        return projection(encodings.intervention(history, mode, donor))

    rows = FeatureRows(projection(raw.before), projection(raw.after), projection(raw.native),
                       raw.actions, raw.outcomes, raw.lag2)
    return fit_latent(name, rows, initializer, initializer, projection.rank)


def fit_control(name, episodes, width, tick):
    start = perf_counter()
    if name == "reservoir":
        reservoir = Reservoir(width)

        def sequence(symbols):
            vectors = [reservoir(symbols[:i + 1]) for i in range(len(symbols))]
            return [(x, x) for x in vectors]

        data = feature_rows(episodes, sequence, tick)
        init = lambda h, _: reservoir(h)
        fit = fit_latent(name, data, init, init)
        fit.fit_seconds = perf_counter() - start
        return fit
    model = CountTransitions(episodes, name == "history")
    count = model.current_counts.size + (model.history_counts.size if model.history else 0)
    return Fit(name, CountsBatch(model), lambda h, _: np.asarray(model.initial(h)),
               lambda h, _: h[-3] if model.history else None,
               perf_counter() - start, 3 if model.history else 1, count)
