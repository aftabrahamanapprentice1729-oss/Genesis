
from pathlib import Path
from collections import defaultdict
import importlib.util
import sys
import csv
import json
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. IMPORT EXISTING GENESIS MODELS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "memoria3",
    ROOT / "experiments"
    / "MEMORIA-0003" / "experiment.py"
)

m3 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m3
spec.loader.exec_module(m3)

m2 = m3.m2
m1 = m3.m1
c2 = m3.c2

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64
DT = 1.0
WINDOW = 20

SEEDS = [132, 133, 134, 135, 136]

TRAIN_LENGTH = 1400
TEST_LENGTH = 700
WASHOUT = 64

LAGS = [0, 1, 2, 4, 8, 16, 32]

PRIMARY_LAGS = [1, 2, 4, 8]
LONG_LAGS = [16, 32]

GAP_DELAYS = [0, 1, 2, 4, 8, 16, 32]
GAP_TRIALS = 64

RIDGE = 0.05
NOISE = 0.10
ABLATION = 0.25

NATIVE = [
    "EQUINOX-S63",
    "RATE-S63"
]

CONTROLLED = [
    "RATE64",
    "RATE128",
    "RATE-M128",
    "RATE-M128_uncoupled",
    "ROT-M128"
]

ROWS = []
TIMINGS = []
STATE_INFO = []


# ==========================================
# 2. CONTROLLED REAL-VALUED DYNAMICS
# ==========================================

class ControlledNetwork:

    def __init__(self, W, name, seed):

        self.channels = (
            1 if name == "RATE64" else 2
        )

        self.x = np.zeros(
            (N, self.channels),
            dtype=np.float64
        )

        norm = np.maximum(
            np.abs(W).sum(axis=1),
            1e-12
        )

        self.C = W / norm[:, None]

        self.gain = (
            0.0
            if name.endswith("uncoupled")
            else 0.60
        )

        rng = np.random.default_rng(
            seed + 40000
        )

        self.permutation = rng.permutation(N)

        if name in ("RATE64", "RATE128"):

            self.tau = np.full(
                self.x.shape, 40.0
            )

        else:

            values = np.geomspace(
                10.0, 320.0, self.x.size
            )

            self.tau = rng.permutation(
                values
            ).reshape(self.x.shape)

        # Exact isolated leak coefficients.
        self.decay = np.exp(
            -DT / self.tau
        )

        # Frequency in radians per millisecond.
        freq = rng.permutation(
            np.linspace(4.0, 24.0, N)
        )

        self.omega = (
            2 * np.pi * freq / 1000.0
        )

        self.rotation = name == "ROT-M128"

        self.cos = np.cos(
            self.omega * DT
        )

        self.sin = np.sin(
            self.omega * DT
        )

    def observe(self, pattern):

        u = (
            np.zeros(N)
            if pattern is None
            else np.asarray(
                pattern, dtype=float
            )
        )

        if self.channels == 1:

            drive = u[:, None]

        else:

            # Equal total input squared norm
            # for one-channel and two-channel
            # systems.

            drive = np.column_stack((
                u,
                u[self.permutation]
            )) / np.sqrt(2)

        for _ in range(WINDOW):

            target = (
                drive
                + self.gain
                * (self.C @ np.tanh(self.x))
            )

            self.x = (
                self.decay * self.x

                + (1 - self.decay)
                * target
            )

            # Exact two-dimensional rotation.
            # ROT-M and RATE-M otherwise share
            # identical parameters.

            if self.rotation:

                a = self.x[:, 0].copy()
                b = self.x[:, 1].copy()

                self.x[:, 0] = (
                    a * self.cos
                    - b * self.sin
                )

                self.x[:, 1] = (
                    a * self.sin
                    + b * self.cos
                )

        return {
            "state": self.x.ravel().copy()
        }


# ==========================================
# 3. EXISTING MEMORIA MODEL ADAPTER
# ==========================================

def flatten_features(value):

    if isinstance(value, dict):

        return np.concatenate([
            flatten_features(value[k])
            for k in sorted(value)
        ])

    if isinstance(value, (tuple, list)):

        return np.concatenate([
            flatten_features(v)
            for v in value
        ])

    a = np.asarray(value)

    if np.iscomplexobj(a):

        return np.concatenate((
            a.real.ravel(),
            a.imag.ravel()
        )).astype(float)

    return a.ravel().astype(float)


class NativeNetwork:

    def __init__(self, W, name, seed):

        architecture, _ = m3.SYSTEMS[name]

        self.name = name

        self.brain = m2.make_brain(
            W,
            architecture,
            seed + 20000,
            batch=1,
            dt=DT
        )

        self.state_name = None

        self.candidates = (
            (
                "z", "Z",
                "state", "x",
                "activity"
            )

            if name == "EQUINOX-S63"

            else (
                "r", "R",
                "x", "state",
                "rate", "rates",
                "activity", "v", "V"
            )
        )

        self.initial = {}

        for key in self.candidates:

            value = getattr(
                self.brain, key, None
            )

            if isinstance(value, np.ndarray):

                self.initial[key] = value.copy()

        self.inspected = False

    def find_state(self):

        for key in self.candidates:

            value = getattr(
                self.brain, key, None
            )

            if not isinstance(
                value, np.ndarray
            ):

                continue

            if key not in self.initial:

                continue

            if not np.issubdtype(
                value.dtype, np.number
            ):

                continue

            if value.size not in (N, 2 * N):

                continue

            if np.array_equal(
                value, self.initial[key]
            ):

                continue

            if self.name == "EQUINOX-S63":

                valid = (
                    np.iscomplexobj(value)
                    or value.size == 2 * N
                )

            else:

                valid = (
                    not np.iscomplexobj(value)
                )

            if valid:

                self.state_name = key

                return

    def observe(self, pattern):

        if pattern is None:

            current = np.zeros((1, N))

        else:

            current = m1.sensory_current(
                np.asarray(pattern)[None, :]
            )

        features = m1.window(
            self.brain, current
        )

        output = {
            "window": flatten_features(features)
        }

        if not self.inspected:

            self.find_state()
            self.inspected = True

        if self.state_name is not None:

            state = getattr(
                self.brain,
                self.state_name
            )

            output["raw"] = flatten_features(
                state
            ).copy()

        return output


# ==========================================
# 4. IDENTICAL EXPERIMENTAL INPUTS
# ==========================================

def inputs(seed):

    rng = np.random.default_rng(
        seed + 10000
    )

    patterns = rng.choice(
        [-1, 1], size=(4, N)
    ).astype(np.int8)

    assert len(
        np.unique(patterns, axis=0)
    ) == 4

    train = rng.integers(
        0, 4, size=TRAIN_LENGTH
    )

    test = rng.integers(
        0, 4, size=TEST_LENGTH
    )

    train_patterns = patterns[train]
    test_patterns = patterns[test]

    noisy = test_patterns.copy()

    noise_mask = (
        rng.random(noisy.shape)
        < NOISE
    )

    noisy[noise_mask] *= -1

    return (
        patterns, train, test,
        train_patterns,
        test_patterns, noisy
    )


def make_gap_stream(patterns, seed):

    rng = np.random.default_rng(seed)

    labels = np.tile(
        np.arange(4),
        GAP_TRIALS // 4
    )

    rng.shuffle(labels)

    stream = []
    indices = []

    for label in labels:

        # Independent preceding experiences.

        for _ in range(4):

            stream.append(
                patterns[rng.integers(4)]
            )

        stream.append(patterns[label])

        cue_index = len(stream) - 1

        for _ in range(max(GAP_DELAYS)):

            stream.append(None)

        indices.append([
            cue_index + lag
            for lag in GAP_DELAYS
        ])

    return (
        stream,
        labels,
        np.asarray(indices)
    )


def collect(factory, stream):

    model = factory()

    start = time.perf_counter()

    data = defaultdict(list)

    for pattern in stream:

        observations = model.observe(pattern)

        for key, x in observations.items():

            assert np.all(np.isfinite(x)), (
                "Nonfinite neural features",
                key
            )

            data[key].append(x.copy())

    elapsed = time.perf_counter() - start

    result = {
        key: np.asarray(values)

        for key, values in data.items()
    }

    for key, X in result.items():

        assert X.ndim == 2
        assert len(X) == len(stream)

    return (
        result,
        elapsed,
        getattr(model, "state_name", None)
    )


# ==========================================
# 5. IDENTICAL RIDGE DECODERS
# ==========================================

class Decoder:

    def __init__(
        self, X, y, classes,
        budget, seed
    ):

        self.mean = X.mean(axis=0)

        self.std = X.std(axis=0)

        self.std = np.where(
            self.std > 1e-8,
            self.std, 1.0
        )

        self.projection = None

        Z = (
            X - self.mean
        ) / self.std

        if (
            budget != "full"
            and Z.shape[1] > int(budget)
        ):

            rng = np.random.default_rng(seed)

            A = rng.normal(
                size=(
                    Z.shape[1],
                    int(budget)
                )
            )

            self.projection, _ = (
                np.linalg.qr(
                    A, mode="reduced"
                )
            )

            Z = Z @ self.projection

        self.dimensions = Z.shape[1]

        Z = np.column_stack((
            Z, np.ones(len(Z))
        ))

        Y = np.eye(classes)[y]

        reg = np.eye(Z.shape[1]) * RIDGE

        # Do not regularize the intercept.
        reg[-1, -1] = 0

        self.W = np.linalg.solve(

            Z.T @ Z / len(Z) + reg,

            Z.T @ Y / len(Z)
        )

    def predict(
        self, X,
        ablate=False,
        seed=0
    ):

        Z = (
            X - self.mean
        ) / self.std

        if self.projection is not None:

            Z = Z @ self.projection

        if ablate:

            rng = np.random.default_rng(seed)

            count = int(
                ABLATION * Z.shape[1]
            )

            removed = rng.choice(
                Z.shape[1],
                size=count,
                replace=False
            )

            # Remove information from decoder
            # features, NOT from neural nodes.

            Z[:, removed] = 0.0

        Z = np.column_stack((
            Z, np.ones(len(Z))
        ))

        return np.argmax(
            Z @ self.W, axis=1
        )


def accuracy(y, prediction, balanced=False):

    if balanced:

        return float(np.mean([

            np.mean(
                prediction[y == c] == c
            )

            for c in np.unique(y)
        ]))

    return float(
        np.mean(y == prediction)
    )


# ==========================================
# 6. CONTINUOUS TEMPORAL MEMORY
# ==========================================

def record(
    seed, track, model,
    view, budget, task,
    condition, lag,
    value, dimensions
):

    ROWS.append({
        "seed": seed,
        "track": track,
        "model": model,
        "view": view,
        "budget": budget,
        "task": task,
        "condition": condition,
        "lag": lag,
        "accuracy": value,
        "decoder_dimensions": dimensions
    })


def evaluate_stream(
    seed, track, model, view,
    budget, X, T, noisy,
    train, test
):

    ix = np.arange(
        WASHOUT, len(train)
    )

    jx = np.arange(
        WASHOUT, len(test)
    )

    tasks = []

    for lag in LAGS:

        tasks.append((
            "memory",
            lag,
            train[ix - lag],
            test[jx - lag],
            4
        ))

    a = train % 2
    b = test % 2

    tasks.extend([

        (
            "xor",
            1,
            a[ix] ^ a[ix - 1],
            b[jx] ^ b[jx - 1],
            2
        ),

        (
            "parity",
            2,
            a[ix] ^ a[ix - 1] ^ a[ix - 2],
            b[jx] ^ b[jx - 1] ^ b[jx - 2],
            2
        )
    ])

    for task, lag, y, target, classes in tasks:

        decoder = Decoder(
            X[ix], y, classes,
            budget, seed + 50000
        )

        conditions = [

            (
                "clean",
                decoder.predict(T[jx])
            ),

            (
                "noisy",
                decoder.predict(noisy[jx])
            ),

            (
                "readout_ablation",

                decoder.predict(
                    T[jx],
                    ablate=True,
                    seed=seed + 60000
                )
            )
        ]

        for condition, prediction in conditions:

            record(
                seed, track, model,
                view, budget,
                task, condition, lag,

                accuracy(
                    target, prediction,
                    balanced=(classes == 2)
                ),

                decoder.dimensions
            )


# ==========================================
# 7. INPUT-FREE INFORMATION RETENTION
# ==========================================

def evaluate_gaps(
    seed, track, model,
    view, budget,
    X, T,
    train_labels, test_labels
):

    # X and T have shape:
    # trials x delays x features.

    fixed = Decoder(
        X[:, 0],
        train_labels,
        4, budget, seed + 50000
    )

    shared = Decoder(
        X.reshape(-1, X.shape[-1]),

        np.repeat(
            train_labels,
            len(GAP_DELAYS)
        ),

        4, budget, seed + 50000
    )

    for k, delay in enumerate(GAP_DELAYS):

        retuned = Decoder(
            X[:, k],
            train_labels,
            4, budget, seed + 50000
        )

        for condition, decoder in (

            ("fixed", fixed),

            ("delay_shared", shared),

            ("delay_specific", retuned)
        ):

            pred = decoder.predict(
                T[:, k]
            )

            record(
                seed, track, model,
                view, budget,
                "input_free",
                condition,
                delay,

                accuracy(
                    test_labels, pred
                ),

                decoder.dimensions
            )


# ==========================================
# 8. SIMPLE HISTORY CONTROL
# ==========================================

def history_control(seed, train, test):

    def representation(s):

        indices = np.arange(2, len(s))

        features = np.column_stack((

            np.eye(4)[s[indices]],

            np.eye(4)[s[indices - 1]],

            np.eye(4)[s[indices - 2]]
        ))

        bits = s % 2

        xor = (
            bits[indices]
            ^ bits[indices - 1]
        )

        parity = (
            xor ^ bits[indices - 2]
        )

        return features, xor, parity

    X, x1, x2 = representation(train)
    T, t1, t2 = representation(test)

    for task, y, target in (

        ("xor", x1, t1),

        ("parity", x2, t2)
    ):

        decoder = Decoder(
            X, y, 2, "full", seed
        )

        record(
            seed,
            "history_control",
            "LINEAR_HISTORY",
            "explicit_history",
            "full",
            task,
            "clean",
            1 if task == "xor" else 2,

            accuracy(
                target,
                decoder.predict(T),
                balanced=True
            ),

            decoder.dimensions
        )

    # An explicit history buffer is a
    # privileged positive control, not a
    # neural memory mechanism.

    for lag in LAGS:

        record(
            seed,
            "history_control",
            "EXACT_HISTORY",
            "explicit_history",
            "full",
            "memory",
            "clean",
            lag,
            1.0,
            None
        )


# ==========================================
# 9. MAIN EVALUATION
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        W, _ = c2.build_reference(seed)

        W = np.asarray(
            W, dtype=np.float64
        )

        assert W.shape == (N, N)
        assert np.all(np.isfinite(W))

        (
            patterns, train, test,
            train_patterns,
            test_patterns, noisy_patterns
        ) = inputs(seed)

        history_control(seed, train, test)

        gap_train, labels_train, idx_train = (
            make_gap_stream(
                patterns, seed + 70000
            )
        )

        gap_test, labels_test, idx_test = (
            make_gap_stream(
                patterns, seed + 80000
            )
        )

        for track, models in (

            ("native", NATIVE),

            ("controlled", CONTROLLED)
        ):

            for name in models:

                if track == "native":

                    def factory():

                        return NativeNetwork(
                            W, name, seed
                        )

                else:

                    def factory():

                        return ControlledNetwork(
                            W, name, seed
                        )

                X, t1, state_name = collect(
                    factory, train_patterns
                )

                T, t2, _ = collect(
                    factory, test_patterns
                )

                Q, t3, _ = collect(
                    factory, noisy_patterns
                )

                GX, t4, _ = collect(
                    factory, gap_train
                )

                GT, t5, _ = collect(
                    factory, gap_test
                )

                assert X.keys() == T.keys()
                assert X.keys() == Q.keys()
                assert X.keys() == GX.keys()
                assert X.keys() == GT.keys()

                TIMINGS.append({

                    "seed": seed,
                    "track": track,
                    "model": name,

                    "train_seconds": t1,
                    "test_seconds": t2,
                    "noise_seconds": t3,
                    "gap_seconds": t4 + t5,

                    "stream_seconds_per_interval":
                        (t1 + t2)
                        / (len(train) + len(test))
                })

                for view in X:

                    STATE_INFO.append({

                        "seed": seed,
                        "track": track,
                        "model": name,
                        "view": view,

                        "native_state_attribute":
                            state_name,

                        "feature_dimensions":
                            X[view].shape[1]
                    })

                    for budget in ("64", "full"):

                        beginning = len(ROWS)

                        evaluate_stream(
                            seed, track, name,
                            view, budget,

                            X[view],
                            T[view],
                            Q[view],

                            train, test
                        )

                        evaluate_gaps(
                            seed, track, name,
                            view, budget,

                            GX[view][idx_train],
                            GT[view][idx_test],

                            labels_train,
                            labels_test
                        )

                        rows = ROWS[beginning:]

                        def score(lags):

                            values = [

                                r["accuracy"]

                                for r in rows

                                if r["task"] == "memory"

                                and r["condition"]
                                == "clean"

                                and r["lag"] in lags
                            ]

                            return np.mean(values)

                        print(

                            f"{name:24s} | "
                            f"{view:6s} | "
                            f"{budget:4s} | "
                            f"Primary "
                            f"{score(PRIMARY_LAGS):.2%} | "
                            f"Long "
                            f"{score(LONG_LAGS):.2%}",

                            flush=True
                        )

                if (
                    track == "native"
                    and state_name is None
                ):

                    print(
                        "NOTE: native raw state was "
                        "not identified; window-only "
                        "results are available.",
                        flush=True
                    )

        write_csv(
            f"seed_{seed}.csv",

            [
                r for r in ROWS
                if r["seed"] == seed
            ]
        )


# ==========================================
# 10. AGGREGATION AND PAIRED ANALYSIS
# ==========================================

def write_csv(name, rows):

    if not rows:

        return

    with open(
        RESULTS / name,
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize():

    keys = [
        "track", "model", "view",
        "budget", "task",
        "condition", "lag"
    ]

    groups = defaultdict(list)

    for r in ROWS:

        key = tuple(
            r[k] for k in keys
        )

        groups[key].append(
            r["accuracy"]
        )

    result = []

    for key, values in groups.items():

        result.append({

            **dict(zip(keys, key)),

            "mean_accuracy": float(
                np.mean(values)
            ),

            "std_accuracy": float(
                np.std(values, ddof=1)
            ) if len(values) > 1 else 0.0,

            "seeds": len(values)
        })

    return result


def architecture_scores():

    groups = defaultdict(list)

    for r in ROWS:

        if r["track"] == "history_control":

            continue

        if r["task"] != "memory":

            continue

        key = (
            r["seed"],
            r["track"],
            r["model"],
            r["view"],
            r["budget"],
            r["condition"]
        )

        groups[key].append(r)

    result = []

    for key, rows in groups.items():

        values = {
            r["lag"]: r["accuracy"]
            for r in rows
        }

        result.append({

            **dict(zip([

                "seed", "track", "model",
                "view", "budget", "condition"

            ], key)),

            "decoder_dimensions":
                rows[0]["decoder_dimensions"],

            "primary_memory": float(np.mean([

                values[k]
                for k in PRIMARY_LAGS

            ])),

            "long_memory": float(np.mean([

                values[k]
                for k in LONG_LAGS

            ]))
        })

    return result


def paired_analysis(scores):

    lookup = {

        (
            r["seed"],
            r["model"],
            r["view"],
            r["budget"],
            r["condition"]
        ): r

        for r in scores
    }

    comparisons = [

        (
            "RATE-S63",
            "EQUINOX-S63",
            "window"
        ),

        (
            "RATE-S63",
            "EQUINOX-S63",
            "raw"
        ),

        (
            "RATE-M128",
            "ROT-M128",
            "state"
        ),

        (
            "RATE-M128",
            "RATE64",
            "state"
        ),

        (
            "RATE-M128",
            "RATE128",
            "state"
        ),

        (
            "RATE-M128",
            "RATE-M128_uncoupled",
            "state"
        )
    ]

    decisions = []

    for a, b, view in comparisons:

        for budget in ("64", "full"):

            for condition in (

                "clean", "noisy",
                "readout_ablation"
            ):

                for metric in (

                    "primary_memory",
                    "long_memory"
                ):

                    differences = []
                    equal_dims = True

                    for seed in SEEDS:

                        x = lookup.get((
                            seed, a, view,
                            budget, condition
                        ))

                        y = lookup.get((
                            seed, b, view,
                            budget, condition
                        ))

                        if x is None or y is None:

                            continue

                        equal_dims &= (
                            x["decoder_dimensions"]
                            == y["decoder_dimensions"]
                        )

                        differences.append(
                            x[metric] - y[metric]
                        )

                    if len(differences) != len(SEEDS):

                        print(
                            "Incomplete comparison:",
                            a, b, view, budget
                        )

                        continue

                    d = np.asarray(differences)

                    gain = float(d.mean())

                    verdict = (
                        a

                        if gain >= 0.03
                        and np.sum(d > 0) >= 4

                        else b

                        if gain <= -0.03
                        and np.sum(d < 0) >= 4

                        else "no_clear_advantage"
                    )

                    row = {

                        "model_a": a,
                        "model_b": b,
                        "view": view,
                        "budget": budget,
                        "condition": condition,
                        "metric": metric,

                        "mean_difference_pp":
                            100 * gain,

                        "positive_seeds":
                            int(np.sum(d > 0)),

                        "negative_seeds":
                            int(np.sum(d < 0)),

                        "equal_decoder_dimensions":
                            bool(equal_dims),

                        "differences_pp":
                            (100 * d).tolist(),

                        "engineering_verdict":
                            verdict
                    }

                    decisions.append(row)

                    if condition == "clean":

                        print(
                            json.dumps(row),
                            flush=True
                        )

    return decisions


# ==========================================
# 11. VISUALIZATION
# ==========================================

def plots(summary):

    for track in ("native", "controlled"):

        for view in (
            ("window", "raw")
            if track == "native"
            else ("state",)
        ):

            for task, condition in (

                ("memory", "clean"),

                ("memory", "noisy"),

                ("memory", "readout_ablation"),

                ("input_free", "fixed"),

                ("input_free", "delay_shared"),

                ("input_free", "delay_specific")
            ):

                fig, ax = plt.subplots(
                    figsize=(10, 6)
                )

                selected = [

                    r for r in summary

                    if r["track"] == track

                    and r["view"] == view

                    and r["budget"] == "64"

                    and r["task"] == task

                    and r["condition"] == condition
                ]

                if not selected:

                    plt.close(fig)
                    continue

                for name in sorted({

                    r["model"]
                    for r in selected

                }):

                    rows = sorted(

                        [
                            r for r in selected
                            if r["model"] == name
                        ],

                        key=lambda r: r["lag"]
                    )

                    x = np.array([
                        r["lag"] for r in rows
                    ])

                    y = 100 * np.array([
                        r["mean_accuracy"]
                        for r in rows
                    ])

                    sd = 100 * np.array([
                        r["std_accuracy"]
                        for r in rows
                    ])

                    if track == "controlled":

                        x *= WINDOW

                    ax.plot(
                        x, y,
                        marker="o",
                        label=name
                    )

                    ax.fill_between(

                        x,
                        np.maximum(y - sd, 0),
                        np.minimum(y + sd, 100),

                        alpha=0.12
                    )

                ax.axhline(
                    25,
                    linestyle="--",
                    color="gray",
                    label="Chance"
                )

                ax.set_ylim(0, 105)

                ax.set_xlabel(

                    "Delay (ms)"

                    if track == "controlled"

                    else "Observation intervals"
                )

                ax.set_ylabel("Accuracy (%)")

                ax.set_title(
                    f"{track} — {view} — "
                    f"{task} — {condition}"
                )

                ax.legend()
                fig.tight_layout()

                fig.savefig(

                    RESULTS /
                    f"{track}_{view}_{task}_{condition}.png",

                    dpi=180
                )

                plt.close(fig)

    # Nonlinear computation.

    for track in ("native", "controlled"):

        view = (
            "window"
            if track == "native"
            else "state"
        )

        models = (
            NATIVE
            if track == "native"
            else CONTROLLED
        )

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        x = np.arange(len(models))

        for k, task in enumerate((
            "xor", "parity"
        )):

            values = []

            for name in models:

                rows = [

                    r for r in summary

                    if r["track"] == track
                    and r["model"] == name
                    and r["view"] == view
                    and r["budget"] == "64"
                    and r["task"] == task
                    and r["condition"] == "clean"
                ]

                assert len(rows) == 1

                values.append(
                    100 * rows[0]["mean_accuracy"]
                )

            ax.bar(

                x + (k - 0.5) * 0.35,
                values,
                width=0.35,
                label=task
            )

        ax.axhline(
            50,
            color="gray",
            linestyle="--"
        )

        ax.set_xticks(
            x, models,
            rotation=25,
            ha="right"
        )

        ax.set_ylim(0, 105)
        ax.set_ylabel("Balanced accuracy (%)")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            RESULTS / f"{track}_nonlinear.png",
            dpi=180
        )

        plt.close(fig)


# ==========================================
# 12. VALIDATION
# ==========================================

def self_test():

    W, _ = c2.build_reference(42)

    W = np.asarray(W, dtype=float)

    a = ControlledNetwork(
        W, "RATE-M128", 42
    )

    b = ControlledNetwork(
        W, "ROT-M128", 42
    )

    np.testing.assert_array_equal(
        a.tau, b.tau
    )

    np.testing.assert_array_equal(
        a.permutation, b.permutation
    )

    np.testing.assert_array_equal(
        a.C, b.C
    )

    assert a.gain == b.gain

    # Turning rotation off must make
    # both controlled systems identical.

    b.rotation = False

    rng = np.random.default_rng(42)

    for _ in range(10):

        p = rng.choice(
            [-1, 1], size=N
        )

        np.testing.assert_allclose(

            a.observe(p)["state"],

            b.observe(p)["state"],

            atol=1e-12
        )

    # Isolated decay without external input.

    isolated = ControlledNetwork(
        W,
        "RATE-M128_uncoupled",
        42
    )

    isolated.x.fill(1.0)

    expected = np.exp(
        -WINDOW * DT / isolated.tau
    )

    isolated.observe(None)

    np.testing.assert_allclose(
        isolated.x, expected,
        atol=1e-12
    )

    # No spontaneous activity in the
    # controlled zero-state systems.

    for name in CONTROLLED:

        model = ControlledNetwork(
            W, name, 42
        )

        np.testing.assert_allclose(
            model.observe(None)["state"],
            0.0,
            atol=1e-12
        )

    # Decoder positive control.

    labels = np.tile(
        np.arange(4), 100
    )

    X = np.eye(4)[labels]

    decoder = Decoder(
        X, labels,
        4, "full", 42
    )

    assert np.all(
        decoder.predict(X) == labels
    )

    # Test native adapters before
    # running the expensive benchmark.

    p = rng.choice(
        [-1, 1], size=N
    )

    for name in NATIVE:

        model = NativeNetwork(
            W, name, 42
        )

        features = model.observe(p)

        assert "window" in features

        for value in features.values():

            assert np.all(
                np.isfinite(value)
            )

        print(
            name,
            "features:",
            {
                key: len(value)
                for key, value in features.items()
            },
            "state attribute:",
            model.state_name,
            flush=True
        )

    print(
        "Controlled dynamics, rotation isolation, "
        "decay, decoder and native adapter "
        "validation passed."
    )


# ==========================================
# 13. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== CHIMERA-0002 VALIDATION ===")

    self_test()

    config = {

        "experiment": "CHIMERA-0002",

        "seeds": SEEDS,

        "native_models": NATIVE,

        "controlled_models": CONTROLLED,

        "neurons": N,

        "controlled_window_ms":
            WINDOW * DT,

        "native_window":
            "Inherited MEMORIA implementation",

        "dt_ms": DT,

        "train_length": TRAIN_LENGTH,

        "test_length": TEST_LENGTH,

        "washout": WASHOUT,

        "lags": LAGS,

        "primary_lags": PRIMARY_LAGS,

        "long_lags": LONG_LAGS,

        "gap_trials_per_split": GAP_TRIALS,

        "noise_probability": NOISE,

        "readout_ablation": ABLATION,

        "ridge": RIDGE,

        "superiority_margin_pp": 3,

        "minimum_positive_seeds": 4
    }

    with open(

        Path(__file__).parent / "config.json",
        "w"

    ) as f:

        json.dump(config, f, indent=4)

    experiment()

    keys = [

        "seed", "track", "model",
        "view", "budget", "task",
        "condition", "lag"
    ]

    assert len({

        tuple(r[k] for k in keys)

        for r in ROWS

    }) == len(ROWS)

    summary = summarize()
    scores = architecture_scores()

    write_csv("evaluations.csv", ROWS)
    write_csv("summary.csv", summary)
    write_csv("architecture_scores.csv", scores)
    write_csv("timings.csv", TIMINGS)
    write_csv("state_info.csv", STATE_INFO)

    print("\n=== PAIRED ANALYSIS ===")

    decisions = paired_analysis(scores)

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(decisions, f, indent=4)

    plots(summary)

    print(
        "\nTotal evaluation records:",
        len(ROWS)
    )

    print(
        "Total elapsed seconds:",
        time.perf_counter() - start
    )

    print("CHIMERA-0002 completed.")


if __name__ == "__main__":

    main()
