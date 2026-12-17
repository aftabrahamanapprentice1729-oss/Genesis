"""Learned conditional object dynamics, probabilistic composition and planning."""

from dataclasses import dataclass

import numpy as np

from .logos import ridge
from .planning import action_sequences
from .reliability import OutcomeCalibration

EPS = 1e-9


def normalize(values):
    values = np.maximum(np.asarray(values, dtype=float), 0)
    total = values.sum(axis=-1, keepdims=True)
    return np.divide(values, total, out=np.full_like(values, 1 / values.shape[-1]), where=total > 0)


class SymbolReadout:
    """LOGOS-style standardized ridge evidence for a variable symbol alphabet."""

    def __init__(self, x, labels, classes):
        x = np.asarray(x)
        self.mean = x.mean(axis=0)
        self.scale = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.)
        self.weights = ridge(self.transform(x), np.eye(classes)[labels], .02)

    def transform(self, x):
        return np.clip((np.asarray(x) - self.mean) / self.scale, -8, 8)

    def scores(self, x):
        values = self.transform(x) @ self.weights[:-1] + self.weights[-1]
        return normalize(np.maximum(values, 1e-6))


class TransitionModel:
    """Fit one mode-conditional transition per action from observed edge samples."""

    def __init__(self, rows, objects, family="ridge"):
        if family not in ("ridge", "graph"):
            raise ValueError("Unknown transition model family")
        self.family = family
        self.objects = objects
        self.counts = np.zeros((2, 2, objects, objects))
        rows = np.asarray(rows, dtype=int).reshape(-1, 4)
        modes, sources, actions, labels = rows.T
        np.add.at(self.counts, (modes, actions, sources, labels), 1.)
        self.weights = None
        if family == "graph":
            pooled = self.counts.sum(axis=0, keepdims=True)
            raw = np.where(self.counts.any(axis=-1, keepdims=True), self.counts, pooled)
            self.matrices = normalize(raw)
            self.parameters = self.counts.size
        else:
            x = self.design(modes, sources)
            one_mode = np.repeat(np.arange(2), objects)
            one_source = np.tile(np.arange(objects), 2)
            design = self.design(one_mode, one_source)
            matrices = []
            weights = []
            for a in range(2):
                chosen = actions == a
                if chosen.any():
                    fitted = ridge(x[chosen], np.eye(objects)[labels[chosen]], .005)
                    p = normalize(design @ fitted[:-1] + fitted[-1])
                else:
                    fitted = np.zeros((x.shape[-1] + 1, objects))
                    p = np.full((2 * objects, objects), 1 / objects)
                weights.append(fitted)
                matrices.append(p.reshape(2, objects, objects))
            self.weights = np.asarray(weights)
            self.parameters = self.weights.size
            self.matrices = np.stack(matrices, axis=1)
        self.counts.flags.writeable = False
        self.matrices.flags.writeable = False
        if self.weights is not None:
            self.weights.flags.writeable = False

    def design(self, mode, source):
        return np.column_stack((np.eye(self.objects)[source], np.eye(2*self.objects)[mode*self.objects+source]))

    def advance(self, belief, action):
        return np.einsum("ms,mst->mt", belief, self.matrices[:, action])

    def sample(self, mode, source, actions, rng):
        outcomes = []
        for action in actions:
            source = int(rng.choice(self.objects, p=self.matrices[mode, action, source]))
            outcomes.append(source)
        return tuple(outcomes)


def initial_belief(mode_scores, object_scores):
    return np.outer(mode_scores, object_scores)


def condition(belief, observation_scores):
    weighted = belief * observation_scores[None, :]
    mass = weighted.sum()
    if mass > EPS:
        return weighted / mass
    return initial_belief(normalize(belief.sum(axis=1)), normalize(observation_scores))


@dataclass(frozen=True)
class Future:
    actions: tuple[int, ...]
    distributions: tuple[np.ndarray, ...]

    @property
    def symbols(self):
        return tuple(int(p.argmax()) for p in self.distributions)

    def goal_score(self, goal):
        return float(self.distributions[-1][goal])

    @property
    def uncertainty(self):
        p = self.distributions[-1]
        return float(-(p*np.log(np.maximum(p, EPS))).sum()/np.log(len(p)))


def imagine(model, belief, horizon):
    """Compose learned stochastic matrices, sharing computation at action prefixes."""
    nodes = {(): (belief, ())}
    futures = []
    for actions in action_sequences(horizon):
        state, history = nodes[actions[:-1]]
        following = model.advance(state, actions[-1])
        distributions = (*history, following.sum(axis=0))
        nodes[actions] = following, distributions
        futures.append(Future(actions, distributions))
    return tuple(futures)


def fixed_rollout(model, belief, actions):
    outcomes = []
    for action in actions:
        belief = model.advance(belief, action)
        outcomes.append(belief.sum(axis=0))
    return Future(tuple(actions), tuple(outcomes))


def select(futures, goal):
    return min(futures, key=lambda f: (-f.goal_score(goal), len(f.actions), f.actions))


def greedy(model, belief, goal, horizon):
    chosen = None
    candidates = []
    actions, path = (), ()
    for _ in range(horizon):
        options = []
        for action in (0, 1):
            after = model.advance(belief, action)
            item = Future((*actions, action), (*path, after.sum(axis=0)))
            options.append((item, after))
            candidates.append(item)
        chosen = select(tuple(future for future, _ in options), goal)
        belief = next(state for future, state in options if future is chosen)
        actions, path = chosen.actions, chosen.distributions
        if chosen.symbols[-1] == goal:
            break
    return chosen, tuple(candidates)


def fit_reliability(examples):
    """Fit terminal confidence to validation outcomes using the SOPHIA calibrator."""
    x, lengths, labels = np.asarray(examples).T
    return OutcomeCalibration(x, lengths, labels)
