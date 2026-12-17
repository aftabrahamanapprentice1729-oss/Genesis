
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import importlib.util
import sys
import time
import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. EXISTING ARCHITECTURES
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "chimera2",
    ROOT / "experiments"
    / "CHIMERA-0002" / "experiment.py"
)

ch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ch
spec.loader.exec_module(ch)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64

SEEDS = [142, 143, 144, 145, 146]

TASKS = [
    "transition",
    "delayed",
    "nonlinear"
]

TRAIN_TRIALS = 600
TEST_TRIALS = 300
CHANGE_AT = 150

NOISE = 0.15
RIDGE = 0.05
ALPHA = 0.20
BUDGET = 128

MATCH_TOLERANCE = 0.125
RETRIEVAL_STEPS = 4
CUE_GAIN = 0.35

MODELS = {
    "CHRONOS": ("C",),
    "EQUINOX": ("E",),
    "RATE-S63": ("R",),
    "CE": ("C", "E"),
    "CR": ("C", "R"),
    "ER": ("E", "R"),
    "TRINITY": ("C", "E", "R"),
    "TRINITY_no_memory": ("C", "E", "R0"),
    "RATE_no_memory": ("R0",),
    "HISTORY": ("H",),
    "HISTORY-NL": ("HN",)
}

ROWS = []
PREDICTIONS = []
TIMINGS = []
MEMORY_INFO = []


# ==========================================
# 2. SENSORY ENCODING
# ==========================================

def bipolar(x):

    return np.where(x >= 0, 1.0, -1.0)


def make_patterns(seed):

    rng = np.random.default_rng(seed)

    while True:

        patterns = np.asarray([

            rng.permutation(
                np.repeat([-1, 1], N // 2)
            )

            for _ in range(4)

        ], dtype=np.int8)

        distances = [

            np.mean(patterns[i] != patterns[j])

            for i, j in combinations(range(4), 2)
        ]

        if min(distances) >= 0.35:

            return patterns


class RateEncoder:

    def __init__(self, W, seed):

        rng = np.random.default_rng(seed + 31000)

        patterns = rng.choice(
            [-1, 1], size=(256, N)
        )

        brain = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

        X = np.asarray([

            brain.observe(p)["raw"]

            for p in patterns
        ])

        assert X.shape == (256, N)

        train = X[:192]
        target = patterns[:192]

        self.mean = train.mean(axis=0)

        self.std = np.where(
            train.std(axis=0) > 1e-8,
            train.std(axis=0),
            1.0
        )

        Z = self.features(train)

        regularizer = np.eye(N + 1) * 0.001
        regularizer[-1, -1] = 0

        self.W = np.linalg.solve(

            Z.T @ Z / len(Z) + regularizer,

            Z.T @ target / len(Z)
        )

        prediction = bipolar(
            self.features(X[192:]) @ self.W
        )

        self.validation_accuracy = float(
            np.mean(prediction == patterns[192:])
        )

    def features(self, x):

        x = np.atleast_2d(x)

        Z = (x - self.mean) / self.std

        return np.column_stack((
            Z, np.ones(len(Z))
        ))

    def encode(self, raw):

        return bipolar(
            self.features(raw) @ self.W
        )[0]


# ==========================================
# 3. RATE ASSOCIATIVE MEMORY
# ==========================================

class AssociativeMemory:

    def __init__(self):

        self.W = np.zeros((N, N))

        self.traces = []
        self.counts = []
        self.consolidated = []

        self.previous = None
        self.writes = 0

    def storkey(self, pattern):

        p = np.asarray(pattern, dtype=float)

        h = self.W @ p

        # H[i,j] excludes the influence
        # of neuron j from neuron i's field.

        H = (
            h[:, None]
            - self.W * p[None, :]
        )

        update = (

            np.outer(p, p)

            - p[:, None] * H.T

            - H * p[None, :]

        ) / N

        np.fill_diagonal(update, 0)

        self.W += update

        self.W = (
            self.W + self.W.T
        ) / 2

        np.fill_diagonal(self.W, 0)

        assert np.all(np.isfinite(self.W))

        self.writes += 1

    def observe(self, pattern):

        if self.traces:

            distance = np.mean(

                np.asarray(self.traces)
                != pattern,

                axis=1
            )

            index = int(np.argmin(distance))

            if distance[index] > MATCH_TOLERANCE:

                index = len(self.traces)

        else:

            index = 0

        if index == len(self.traces):

            # Bounded temporary storage.

            if len(self.traces) >= 32:
                return

            self.traces.append(pattern.copy())
            self.counts.append(0)
            self.consolidated.append(False)

        # Repeated observations of the same
        # ongoing encounter are not new episodes.

        if index == self.previous:
            return

        self.previous = index

        self.counts[index] += 1

        if (

            self.counts[index] >= 2

            and not self.consolidated[index]
        ):

            self.storkey(self.traces[index])

            self.consolidated[index] = True

    def recall(self, pattern):

        state = pattern.copy()

        # Synchronous bounded retrieval.
        # The sensory cue remains a soft anchor.

        for _ in range(RETRIEVAL_STEPS):

            state = bipolar(

                self.W @ state
                + CUE_GAIN * pattern
            )

        return state


def familiarization_stream(patterns, seed):

    rng = np.random.default_rng(
        seed + 32000
    )

    order = np.concatenate([

        rng.permutation(4)

        for _ in range(8)
    ])

    return patterns[order]


def prepare_memory(W, seed, patterns):

    encoder = RateEncoder(W, seed)

    brain = ch.NativeNetwork(
        W, "RATE-S63", seed
    )

    memory = AssociativeMemory()

    familiar = familiarization_stream(
        patterns, seed
    )

    for p in familiar:

        raw = brain.observe(p)["raw"]

        memory.observe(
            encoder.encode(raw)
        )

    diagnostics = {
        "seed": seed,
        "calibration_accuracy":
            encoder.validation_accuracy,
        "temporary_traces": len(memory.traces),
        "consolidation_writes": memory.writes,
        "max_absolute_weight":
            float(np.abs(memory.W).max())
    }

    MEMORY_INFO.append(diagnostics)

    print(
        "RATE memory:", diagnostics,
        flush=True
    )

    # A failed encoder would invalidate
    # interpretation of associative retrieval.

    assert encoder.validation_accuracy >= 0.95, (
        "RATE calibration below 95%; "
        "inspect encoding before proceeding."
    )

    return encoder, memory, familiar


# ==========================================
# 4. TRINITY NEURAL SUBSTRATE
# ==========================================

class Trinity:

    def __init__(self, W, seed, encoder, memory):

        # CHRONOS is the unchanged ROT-M128.

        self.chronos = ch.ControlledNetwork(
            W, "ROT-M128", seed
        )

        self.equinox = ch.NativeNetwork(
            W, "EQUINOX-S63", seed
        )

        self.rate = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

        self.encoder = encoder
        self.memory = memory

        self.elapsed = defaultdict(float)
        self.observations = 0

    def observe(self, pattern):

        start = time.perf_counter()

        C = self.chronos.observe(
            pattern
        )["state"]

        self.elapsed["CHRONOS"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        E = self.equinox.observe(
            pattern
        )["raw"]

        self.elapsed["EQUINOX"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        raw = self.rate.observe(
            pattern
        )["raw"]

        encoded = self.encoder.encode(raw)

        self.elapsed["RATE_encoding"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        retrieved = self.memory.recall(
            encoded
        )

        self.elapsed["RATE_retrieval"] += (
            time.perf_counter() - start
        )

        # Same RATE features, with and
        # without associative reconstruction.

        R = np.concatenate((raw, retrieved))

        R0 = np.concatenate((raw, encoded))

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (128,)
        assert R0.shape == (128,)

        self.observations += 1

        result = {
            "C": C,
            "E": E,
            "R": R,
            "R0": R0
        }

        for x in result.values():

            assert np.all(np.isfinite(x))

        return result


# ==========================================
# 5. PREDICTIVE ENVIRONMENTS
# ==========================================

def rule(contexts, task):

    if task == "transition":

        return (
            contexts[:, -1] + 1
        ) % 4

    if task == "delayed":

        return contexts[:, 0].copy()

    if task == "nonlinear":

        return (
            contexts[:, -2]
            ^ contexts[:, -1]
        )

    raise ValueError(task)


def make_stream(patterns, seed, task, training):

    rng = np.random.default_rng(seed)

    count = (
        TRAIN_TRIALS
        if training
        else TEST_TRIALS
    )

    contexts = rng.integers(
        0, 4, size=(count, 4)
    )

    target = rule(contexts, task)

    if not training:

        # Unannounced change of mapping.
        # The prediction model is never
        # supplied CHANGE_AT as an input.

        target[CHANGE_AT:] ^= 3

    ids = np.column_stack((
        contexts, target
    ))

    sensory = patterns[ids].copy()

    return sensory, target


def corrupt(sensory, seed):

    rng = np.random.default_rng(seed)

    x = sensory.copy()

    mask = rng.random(x.shape) < NOISE

    x[mask] *= -1

    return x


# ==========================================
# 6. EXPLICIT HISTORY CONTROLS
# ==========================================

def history_features(context, patterns):

    # Privileged baseline:
    # known sensory prototypes, but only
    # observations available before prediction.

    distance = np.mean(

        context[:, None, :]
        != patterns[None, :, :],

        axis=-1
    )

    ids = distance.argmin(axis=1)

    onehot = np.eye(4)[ids]

    linear = onehot.ravel()

    interactions = [

        np.outer(
            onehot[i],
            onehot[j]
        ).ravel()

        for i, j in combinations(range(4), 2)
    ]

    nonlinear = np.concatenate(
        [linear] + interactions
    )

    return linear, nonlinear


# ==========================================
# 7. CAUSAL FEATURE COLLECTION
# ==========================================

def collect(

    W, seed, task, condition,

    sensory, patterns,

    encoder, memory, familiar
):

    brain = Trinity(
        W, seed, encoder, memory
    )

    # Identical prior familiarization.
    # Memory weights remain frozen.

    for p in familiar:

        brain.observe(p)

    data = defaultdict(list)

    for trial in sensory:

        # Observe only the four context events.

        for p in trial[:4]:

            features = brain.observe(p)

        H, HN = history_features(
            trial[:4], patterns
        )

        features["H"] = H
        features["HN"] = HN

        # Capture the neural state BEFORE
        # the actual target is observed.

        for key, x in features.items():

            data[key].append(x.copy())

        # The outcome now enters the brain.
        # It may influence future trials,
        # but cannot change the saved prediction
        # features for the current trial.

        brain.observe(trial[4])

    for key, elapsed in brain.elapsed.items():

        TIMINGS.append({
            "seed": seed,
            "task": task,
            "condition": condition,
            "component": key,
            "observations": brain.observations,
            "seconds": elapsed,
            "ms_per_observation":
                1000 * elapsed / brain.observations
        })

    return {

        key: np.asarray(values)

        for key, values in data.items()
    }


# ==========================================
# 8. MATCHED FEATURE FUSION
# ==========================================

class Fusion:

    def __init__(self, X, budget, seed):

        self.mean = X.mean(axis=0)

        self.std = np.where(

            X.std(axis=0) > 1e-8,

            X.std(axis=0),

            1.0
        )

        self.projection = None

        if budget != "full":

            if X.shape[1] > int(budget):

                rng = np.random.default_rng(seed)

                A = rng.normal(
                    size=(X.shape[1], int(budget))
                )

                self.projection, _ = np.linalg.qr(
                    A, mode="reduced"
                )

    def transform(self, X):

        Z = np.clip(

            (X - self.mean) / self.std,

            -8.0, 8.0
        )

        if self.projection is not None:

            Z = Z @ self.projection

        return np.column_stack((
            Z, np.ones(len(Z))
        ))


# ==========================================
# 9. PREDICTION AND ONLINE LEARNING
# ==========================================

class Predictor:

    def __init__(self, X, y):

        Y = np.eye(4)[y]

        reg = np.eye(X.shape[1]) * RIDGE

        reg[-1, -1] = 0

        self.W = np.linalg.solve(

            X.T @ X / len(X) + reg,

            X.T @ Y / len(X)
        )

    def predict(self, x):

        scores = x @ self.W

        return int(scores.argmax()), scores

    def learn(self, x, target, scores):

        error = (
            np.eye(4)[target] - scores
        )

        denominator = max(
            1.0, float(x @ x)
        )

        self.W += (

            ALPHA

            * np.outer(x, error)

            / denominator
        )

        assert np.all(np.isfinite(self.W))


def evaluate(

    seed, task, model, budget,

    condition, policy,

    predictor, X, targets
):

    for i, (x, target) in enumerate(
        zip(X, targets)
    ):

        prediction, scores = predictor.predict(x)

        # Prediction error is calculated
        # only after observing the outcome.

        error = (
            np.eye(4)[target] - scores
        )

        PREDICTIONS.append({
            "seed": seed,
            "task": task,
            "model": model,
            "budget": budget,
            "condition": condition,
            "policy": policy,
            "trial": i,

            "phase": (
                "stable"
                if i < CHANGE_AT
                else "changed"
            ),

            "target": int(target),
            "prediction": prediction,

            "correct": int(
                prediction == target
            ),

            "squared_error":
                float(np.mean(error ** 2))
        })

        if policy == "adaptive":

            # No rule or boundary information
            # is given to this learning update.

            predictor.learn(
                x, target, scores
            )


# ==========================================
# 10. FULL EXPERIMENT
# ==========================================

def concatenate(data, parts):

    return np.concatenate(

        [data[key] for key in parts],

        axis=1
    )


def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        W, _ = ch.c2.build_reference(seed)

        W = np.asarray(W, dtype=float)

        patterns = make_patterns(seed + 10000)

        encoder, memory, familiar = prepare_memory(
            W, seed, patterns
        )

        # Check that prediction evaluation
        # never modifies associative weights.

        initial_memory = memory.W.copy()

        for task_index, task in enumerate(TASKS):

            print(
                f"\n--- {task} ---",
                flush=True
            )

            base = (
                seed * 100000
                + task_index * 1000
            )

            train, train_y = make_stream(
                patterns, base + 1, task, True
            )

            test, test_y = make_stream(
                patterns, base + 2, task, False
            )

            noisy = corrupt(test, base + 3)

            datasets = {}

            for name, sensory in (

                ("train", train),
                ("clean", test),
                ("noisy", noisy)
            ):

                datasets[name] = collect(

                    W, seed, task, name,

                    sensory, patterns,

                    encoder, memory, familiar
                )

            for model, parts in MODELS.items():

                X = concatenate(
                    datasets["train"], parts
                )

                budgets = (

                    ("128", "full")

                    if X.shape[1] > BUDGET

                    else ("128",)
                )

                for budget in budgets:

                    fusion = Fusion(
                        X, budget, seed + 40000
                    )

                    Z = fusion.transform(X)

                    start = len(PREDICTIONS)

                    for condition, policy in (

                        ("clean", "frozen"),
                        ("clean", "adaptive"),
                        ("noisy", "frozen")
                    ):

                        predictor = Predictor(
                            Z, train_y
                        )

                        T = fusion.transform(

                            concatenate(

                                datasets[condition],
                                parts
                            )
                        )

                        evaluate(

                            seed, task, model,

                            budget, condition,
                            policy,

                            predictor, T, test_y
                        )

                    current = [

                        r["correct"]

                        for r in PREDICTIONS[start:]

                        if r["condition"] == "clean"

                        and r["policy"] == "frozen"

                        and r["phase"] == "stable"
                    ]

                    print(

                        f"{model:24s} | "
                        f"{budget:4s} | "
                        f"stable {np.mean(current):.2%}",

                        flush=True
                    )

        np.testing.assert_array_equal(
            memory.W, initial_memory
        )


# ==========================================
# 11. AGGREGATION
# ==========================================

def write_csv(name, rows):

    if not rows:
        return

    with open(
        RESULTS / name, "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


GROUP_KEYS = [

    "seed", "task", "model",

    "budget", "condition",
    "policy"
]


def summarize():

    groups = defaultdict(list)

    for r in PREDICTIONS:

        key = tuple(
            r[k] for k in GROUP_KEYS
        )

        groups[key].append(r)

    for key, data in groups.items():

        data.sort(key=lambda r: r["trial"])

        assert len(data) == TEST_TRIALS

        segments = {

            "stable":
                data[:CHANGE_AT],

            "changed":
                data[CHANGE_AT:],

            "early_change":
                data[CHANGE_AT:CHANGE_AT + 50],

            "late_change":
                data[-50:]
        }

        for segment, values in segments.items():

            ROWS.append({

                **dict(zip(GROUP_KEYS, key)),

                "segment": segment,

                "accuracy": float(np.mean([

                    r["correct"]
                    for r in values
                ])),

                "prediction_error": float(np.mean([

                    r["squared_error"]
                    for r in values
                ])),

                "trials": len(values)
            })

    aggregate = defaultdict(list)

    keys = GROUP_KEYS[1:] + ["segment"]

    for r in ROWS:

        key = tuple(r[k] for k in keys)

        aggregate[key].append(r)

    summary = []

    for key, values in aggregate.items():

        assert len(values) == len(SEEDS)

        accuracy = [
            r["accuracy"] for r in values
        ]

        summary.append({

            **dict(zip(keys, key)),

            "accuracy": float(
                np.mean(accuracy)
            ),

            "std_accuracy": float(
                np.std(accuracy, ddof=1)
            ),

            "prediction_error": float(np.mean([

                r["prediction_error"]
                for r in values
            ])),

            "seeds": len(values)
        })

    return summary


# ==========================================
# 12. PAIRED ARCHITECTURE DECISIONS
# ==========================================

def paired_analysis():

    lookup = {

        tuple(
            r[k] for k in GROUP_KEYS
            + ["segment"]
        ): r["accuracy"]

        for r in ROWS
    }

    comparisons = [

        ("TRINITY", model)

        for model in MODELS

        if model != "TRINITY"
    ]

    comparisons.append((
        "RATE-S63", "RATE_no_memory"
    ))

    decisions = []

    for a, b in comparisons:

        for task in TASKS + ["all"]:

            tasks = (
                TASKS if task == "all"
                else [task]
            )

            for condition in ("clean", "noisy"):

                differences = []

                for seed in SEEDS:

                    values = []

                    for name in tasks:

                        key = (

                            "128", condition,

                            "frozen", "stable"
                        )

                        values.append(

                            lookup[(seed, name, a) + key]

                            - lookup[(seed, name, b) + key]
                        )

                    differences.append(
                        np.mean(values)
                    )

                d = np.asarray(differences)

                gain = float(d.mean())

                winner = (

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

                    "task": task,

                    "condition": condition,

                    "mean_difference_pp":
                        100 * gain,

                    "positive_seeds":
                        int(np.sum(d > 0)),

                    "negative_seeds":
                        int(np.sum(d < 0)),

                    "differences_pp":
                        (100 * d).tolist(),

                    "verdict": winner
                }

                decisions.append(row)

                if task == "all":

                    print(json.dumps(row))

    return decisions


# ==========================================
# 13. PLOTS
# ==========================================

def plots(summary):

    models = list(MODELS)

    def score(

        task, model, condition,
        policy, segment
    ):

        values = [

            r["accuracy"]

            for r in summary

            if r["task"] == task

            and r["model"] == model

            and r["budget"] == "128"

            and r["condition"] == condition

            and r["policy"] == policy

            and r["segment"] == segment
        ]

        assert len(values) == 1

        return 100 * values[0]

    for condition in ("clean", "noisy"):

        matrix = np.asarray([

            [

                score(
                    task, model, condition,
                    "frozen", "stable"
                )

                for task in TASKS
            ]

            for model in models
        ])

        fig, ax = plt.subplots(figsize=(9, 8))

        image = ax.imshow(
            matrix,
            vmin=0, vmax=100,
            cmap="viridis",
            aspect="auto"
        )

        for i in range(len(models)):

            for j in range(len(TASKS)):

                ax.text(

                    j, i,

                    f"{matrix[i,j]:.1f}",

                    ha="center",
                    va="center",

                    color=(
                        "white"
                        if matrix[i,j] < 65
                        else "black"
                    )
                )

        ax.set_xticks(
            range(len(TASKS)), TASKS
        )

        ax.set_yticks(
            range(len(models)), models
        )

        ax.set_title(
            f"PREDICTION-0001 — {condition}"
        )

        fig.colorbar(image, ax=ax)

        fig.tight_layout()

        fig.savefig(
            RESULTS / f"prediction_{condition}.png",
            dpi=180
        )

        plt.close(fig)

    # Learning curves after the rule changes.

    selected = [

        "CHRONOS",
        "EQUINOX",
        "RATE-S63",
        "TRINITY",
        "HISTORY-NL"
    ]

    for task in TASKS:

        fig, ax = plt.subplots(figsize=(11, 6))

        for model in selected:

            trials = defaultdict(list)

            for r in PREDICTIONS:

                if (

                    r["task"] == task

                    and r["model"] == model

                    and r["budget"] == "128"

                    and r["condition"] == "clean"

                    and r["policy"] == "adaptive"
                ):

                    trials[r["trial"]].append(
                        r["correct"]
                    )

            y = np.asarray([

                np.mean(trials[i])

                for i in range(TEST_TRIALS)
            ])

            window = 20

            smoothed = np.convolve(

                y,

                np.ones(window) / window,

                mode="valid"
            )

            ax.plot(

                np.arange(window - 1, TEST_TRIALS),

                100 * smoothed,

                label=model
            )

        ax.axvline(
            CHANGE_AT,
            color="black",
            linestyle=":"
        )

        ax.axhline(
            25,
            color="gray",
            linestyle="--"
        )

        ax.set_ylim(0, 105)
        ax.set_xlabel("Prediction trial")
        ax.set_ylabel("Rolling accuracy (%)")

        ax.set_title(
            f"Adaptation — {task}"
        )

        ax.legend()
        fig.tight_layout()

        fig.savefig(

            RESULTS / f"adaptation_{task}.png",

            dpi=180
        )

        plt.close(fig)

    # Frozen versus adaptive performance.

    for task in TASKS:

        x = np.arange(len(models))

        fig, ax = plt.subplots(figsize=(13, 6))

        for j, policy in enumerate((
            "frozen", "adaptive"
        )):

            values = [

                score(

                    task, model, "clean",

                    policy, "late_change"
                )

                for model in models
            ]

            ax.bar(

                x + (j - 0.5) * 0.35,

                values,

                width=0.35,

                label=policy
            )

        ax.set_xticks(
            x, models,
            rotation=30,
            ha="right"
        )

        ax.set_ylim(0, 105)

        ax.set_ylabel("Accuracy (%)")

        ax.set_title(
            f"Recovery after change — {task}"
        )

        ax.legend()
        fig.tight_layout()

        fig.savefig(

            RESULTS / f"recovery_{task}.png",

            dpi=180
        )

        plt.close(fig)


# ==========================================
# 14. VALIDATION
# ==========================================

def self_test():

    rng = np.random.default_rng(42)

    memory = AssociativeMemory()

    p = rng.choice(
        [-1.0, 1.0], size=N
    )

    memory.storkey(p)

    np.testing.assert_allclose(

        memory.W,

        (np.outer(p, p) - np.eye(N)) / N
    )

    assert np.allclose(
        memory.W, memory.W.T
    )

    noisy = p.copy()
    noisy[:8] *= -1

    assert np.all(
        memory.recall(noisy) == p
    )

    # Verify that continuing an encounter
    # does not cause repeated consolidation.

    gate = AssociativeMemory()

    for _ in range(10):
        gate.observe(p)

    assert gate.writes == 0

    gate.observe(-p)
    gate.observe(p)

    assert gate.writes == 1

    # Correct symbolic rules.

    contexts = np.array([[0, 3, 2, 1]])

    assert rule(contexts, "transition")[0] == 2

    assert rule(contexts, "delayed")[0] == 0

    assert rule(contexts, "nonlinear")[0] == 3

    # Decoder positive control.

    y = np.tile(
        np.arange(4), 100
    )

    X = np.column_stack((

        np.eye(4)[y],

        np.ones(len(y))
    ))

    predictor = Predictor(X, y)

    assert all(

        predictor.predict(x)[0] == label

        for x, label in zip(X, y)
    )

    # Online learning must move scores
    # toward the observed target.

    x = X[0]

    _, before = predictor.predict(x)

    old_error = np.linalg.norm(

        np.eye(4)[1] - before
    )

    predictor.learn(x, 1, before)

    _, after = predictor.predict(x)

    new_error = np.linalg.norm(

        np.eye(4)[1] - after
    )

    assert new_error < old_error

    # Projection and dimensionality.

    A = rng.normal(size=(400, 384))

    fusion = Fusion(A, "128", 42)

    assert fusion.transform(A).shape == (
        400, 129
    )

    np.testing.assert_allclose(

        fusion.projection.T @ fusion.projection,

        np.eye(128),

        atol=1e-10
    )

    # Validate the inherited model interfaces.

    W, _ = ch.c2.build_reference(42)

    W = np.asarray(W, dtype=float)

    patterns = make_patterns(42)

    encoder = RateEncoder(W, 42)

    memory = AssociativeMemory()

    first = Trinity(
        W, 42, encoder, memory
    )

    second = Trinity(
        W, 42, encoder, memory
    )

    # Different future outcomes must not
    # change the preceding prediction state.

    for cue in patterns:

        a = first.observe(cue)
        b = second.observe(cue)

    snapshots = {

        k: value.copy()

        for k, value in a.items()
    }

    for k in a:

        np.testing.assert_allclose(
            a[k], b[k], atol=1e-12
        )

    first.observe(patterns[0])
    second.observe(patterns[1])

    for k in a:

        np.testing.assert_array_equal(

            a[k], snapshots[k]
        )

    print(
        "Storkey, retrieval, recurrence gate, "
        "symbolic rules, online learning, "
        "fusion and causal-state validation passed."
    )


# ==========================================
# 15. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== PREDICTION-0001 VALIDATION ===")

    self_test()

    config = {

        "experiment": "PREDICTION-0001",

        "architecture": "TRINITY-v0.1",

        "chronos_implementation":
            "CHIMERA-0002 ROT-M128",

        "seeds": SEEDS,

        "tasks": TASKS,

        "models": MODELS,

        "neurons_per_branch": N,

        "train_trials": TRAIN_TRIALS,

        "test_trials": TEST_TRIALS,

        "rule_change_at": CHANGE_AT,

        "noise_probability": NOISE,

        "primary_decoder_budget": BUDGET,

        "ridge": RIDGE,

        "online_alpha": ALPHA,

        "memory_match_tolerance":
            MATCH_TOLERANCE,

        "retrieval_steps": RETRIEVAL_STEPS,

        "cue_gain": CUE_GAIN,

        "memory_learning":
            "two-encounter consolidation "
            "during familiarization only",

        "superiority_margin_pp": 3,

        "minimum_positive_seeds": 4
    }

    with open(

        Path(__file__).parent / "config.json",
        "w"

    ) as f:

        json.dump(config, f, indent=4)

    experiment()

    keys = GROUP_KEYS + ["trial"]

    assert len({

        tuple(r[k] for k in keys)

        for r in PREDICTIONS

    }) == len(PREDICTIONS)

    summary = summarize()

    write_csv(
        "predictions.csv", PREDICTIONS
    )

    write_csv(
        "seed_summary.csv", ROWS
    )

    write_csv(
        "summary.csv", summary
    )

    write_csv(
        "timings.csv", TIMINGS
    )

    write_csv(
        "memory_info.csv", MEMORY_INFO
    )

    print("\n=== PAIRED ANALYSIS ===")

    decisions = paired_analysis()

    write_csv(
        "paired.csv", decisions
    )

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(decisions, f, indent=4)

    plots(summary)

    print(
        "\nTotal prediction records:",
        len(PREDICTIONS)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print("PREDICTION-0001 completed.")


if __name__ == "__main__":

    main()
