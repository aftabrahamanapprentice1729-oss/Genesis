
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
# 1. IMPORT TRINITY v0.1
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "prediction1",
    ROOT / "experiments"
    / "PREDICTION-0001" / "experiment.py"
)

p1 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p1
spec.loader.exec_module(p1)

ch = p1.ch

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N = 64

SEEDS = [152, 153, 154, 155, 156]

TASKS = p1.TASKS.copy()

NOISE_LEVELS = [0.0, 0.05, 0.15, 0.25, 0.30]

PERCEPTION = [
    "parallel",
    "serial",
    "gated",
    "template",
    "oracle"
]

MODELS = [
    "CE",
    "TRINITY_v1",
    "TRINITY_serial",
    "TRINITY_gated",
    "TEMPLATE_CE",
    "ORACLE_CE"
]

LEARNERS = [
    "frozen",
    "nlms_original",
    "nlms_fast",
    "rls",
    "rls_triggered"
]

TRAIN_TRIALS = p1.TRAIN_TRIALS
TEST_TRIALS = p1.TEST_TRIALS
CHANGE_AT = p1.CHANGE_AT

BUDGET = 128

ALIGNMENT_THRESHOLD = 0.80
DISTANCE_THRESHOLD = 0.30

RLS_FORGETTING = 0.98
RLS_RESET_SCALE = 1.0

ERROR_EMA_RATE = 0.15
ERROR_THRESHOLD = 0.30
RESET_COOLDOWN = 30

PREDICTIONS = []
PERCEPTIONS = []
NOVELTY = []
TIMINGS = []
MEMORY_INFO = []


# ==========================================
# 2. ASSOCIATIVE CONFIDENCE
# ==========================================

def alignment(M, a):

    h = M @ a

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(h)
    )

    if denominator < 1e-12:
        return 0.0

    return float(np.clip(
        np.dot(a, h) / denominator,
        -1.0, 1.0
    ))


def gated_reconstruction(memory, encoded):

    reconstructed = memory.recall(encoded)

    familiarity = alignment(
        memory.W, reconstructed
    )

    distance = float(
        np.mean(reconstructed != encoded)
    )

    accepted = (
        familiarity >= ALIGNMENT_THRESHOLD
        and distance <= DISTANCE_THRESHOLD
    )

    return (
        reconstructed,
        accepted,
        familiarity,
        distance
    )


def nearest_template(encoded, templates):

    templates = np.asarray(templates)

    if len(templates) == 0:
        return encoded.copy()

    distance = np.mean(
        templates != encoded,
        axis=1
    )

    candidates = np.flatnonzero(
        distance == distance.min()
    )

    # Preserve the observation in case
    # of an ambiguous nearest match.

    if len(candidates) != 1:
        return encoded.copy()

    return templates[candidates[0]].copy()


# ==========================================
# 3. TRINITY v0.2 SENSORY PROCESSING
# ==========================================

class TrinityV2:

    def __init__(
        self, W, seed,
        encoder, memory, mode
    ):

        self.mode = mode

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

        self.elapsed = 0.0

        # Template control uses only patterns
        # actually acquired during familiarization.

        self.templates = [
            trace.copy()
            for trace, stored in zip(
                memory.traces,
                memory.consolidated
            )
            if stored
        ]

    def observe(self, pattern, oracle=None):

        start = time.perf_counter()

        raw = self.rate.observe(
            pattern
        )["raw"]

        encoded = self.encoder.encode(raw)

        (
            retrieved,
            accepted,
            familiarity,
            distance
        ) = gated_reconstruction(
            self.memory, encoded
        )

        if self.mode == "parallel":

            forwarded = pattern.copy()

        elif self.mode == "serial":

            forwarded = retrieved.copy()

        elif self.mode == "gated":

            forwarded = (
                retrieved.copy()
                if accepted
                else pattern.copy()
            )

        elif self.mode == "template":

            forwarded = nearest_template(
                encoded, self.templates
            )

        elif self.mode == "oracle":

            assert oracle is not None

            forwarded = oracle.copy()

        else:

            raise ValueError(self.mode)

        C = self.chronos.observe(
            forwarded
        )["state"]

        E = self.equinox.observe(
            forwarded
        )["raw"]

        R = np.concatenate((
            raw, retrieved
        ))

        self.elapsed += (
            time.perf_counter() - start
        )

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (128,)

        return {

            "C": C,
            "E": E,
            "R": R,

            "encoded": encoded,
            "retrieved": retrieved,
            "forwarded": forwarded,

            "accepted": accepted,
            "familiarity": familiarity,
            "distance": distance
        }


# ==========================================
# 4. CONTROLLED SENSORY CORRUPTION
# ==========================================

def corrupt(sensory, probability, seed):

    rng = np.random.default_rng(seed)

    corrupted = sensory.copy()

    # The same random field is used across
    # noise levels, making corruption nested.

    mask = (
        rng.random(corrupted.shape)
        < probability
    )

    corrupted[mask] *= -1

    return corrupted


# ==========================================
# 5. CAUSAL NEURAL FEATURE COLLECTION
# ==========================================

def collect(
    W, seed, task, mode, noise,
    sensory, clean,
    encoder, memory, familiar,
    training=False
):

    brain = TrinityV2(
        W, seed, encoder, memory, mode
    )

    for p in familiar:

        brain.observe(
            p,
            oracle=p if mode == "oracle"
            else None
        )

    CE = []
    CER = []

    for trial_id, trial in enumerate(sensory):

        for event_id, pattern in enumerate(trial):

            truth = clean[trial_id, event_id]

            # Clean sensory input is NEVER
            # supplied to ordinary architectures.

            output = brain.observe(

                pattern,

                oracle=truth
                if mode == "oracle"
                else None
            )

            if not training:

                PERCEPTIONS.append({

                    "seed": seed,
                    "task": task,
                    "mode": mode,
                    "noise": noise,
                    "trial": trial_id,
                    "event": event_id,

                    "input_accuracy": float(
                        np.mean(pattern == truth)
                    ),

                    "encoded_accuracy": float(
                        np.mean(
                            output["encoded"]
                            == truth
                        )
                    ),

                    "retrieved_accuracy": float(
                        np.mean(
                            output["retrieved"]
                            == truth
                        )
                    ),

                    "forwarded_accuracy": float(
                        np.mean(
                            output["forwarded"]
                            == truth
                        )
                    ),

                    "exact_forwarded": int(
                        np.all(
                            output["forwarded"]
                            == truth
                        )
                    ),

                    "gate_accepted": int(
                        output["accepted"]
                    ),

                    "familiarity":
                        output["familiarity"],

                    "distance":
                        output["distance"]
                })

            if event_id == 3:

                # Prediction state is recorded
                # before the fifth event arrives.

                ce = np.concatenate((
                    output["C"],
                    output["E"]
                ))

                cer = np.concatenate((
                    output["C"],
                    output["E"],
                    output["R"]
                ))

                CE.append(ce)
                CER.append(cer)

    TIMINGS.append({

        "seed": seed,
        "task": task,
        "mode": mode,
        "noise": noise,
        "training": int(training),

        "observations":
            sensory.shape[0] * 5
            + len(familiar),

        "seconds": brain.elapsed
    })

    return {

        "CE": np.asarray(CE),
        "CER": np.asarray(CER)
    }


# ==========================================
# 6. UNFAMILIAR EXPERIENCE TEST
# ==========================================

def unfamiliarity_test(
    W, seed, patterns,
    encoder, memory, familiar
):

    rng = np.random.default_rng(
        seed + 91000
    )

    unknown = []

    # Test genuinely dissimilar patterns,
    # as well as unfamiliar patterns that
    # resemble previously learned ones.

    for kind in ("distant", "related"):

        for _ in range(128):

            if kind == "distant":

                while True:

                    p = rng.choice(
                        [-1, 1], size=N
                    )

                    if np.min(
                        np.mean(
                            patterns != p,
                            axis=1
                        )
                    ) >= 0.35:

                        break

            else:

                p = patterns[
                    rng.integers(4)
                ].copy()

                changed = rng.choice(
                    N, size=12,
                    replace=False
                )

                p[changed] *= -1

            unknown.append((kind, p))

    for i, (kind, truth) in enumerate(unknown):

        brain = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

        for p in familiar:

            brain.observe(p)

        encoded = encoder.encode(
            brain.observe(truth)["raw"]
        )

        (
            retrieved,
            accepted,
            familiarity,
            distance
        ) = gated_reconstruction(
            memory, encoded
        )

        forwarded = (
            retrieved if accepted else truth
        )

        NOVELTY.append({

            "seed": seed,
            "trial": i,
            "kind": kind,

            "accepted": int(accepted),

            "changed_by_gate": int(
                np.any(forwarded != truth)
            ),

            "forwarded_accuracy": float(
                np.mean(forwarded == truth)
            ),

            "familiarity": familiarity,

            "distance": distance
        })


# ==========================================
# 7. ONLINE LEARNING ALGORITHMS
# ==========================================

class OnlinePredictor:

    def __init__(self, X, y, policy):

        initial = p1.Predictor(X, y)

        self.W = initial.W.copy()
        self.policy = policy

        self.error_ema = 0.0
        self.cooldown = 0
        self.resets = 0

        # Use the covariance corresponding
        # to the original ridge-trained solution.

        reg = np.eye(X.shape[1]) * p1.RIDGE
        reg[-1, -1] = 0.0

        A = (
            X.T @ X
            + len(X) * reg
        )

        self.P = np.linalg.inv(A)

    def predict(self, x):

        scores = x @ self.W

        return (
            int(scores.argmax()),
            scores
        )

    def learn(self, x, target, scores):

        error = (
            np.eye(4)[target]
            - scores
        )

        loss = float(np.mean(error ** 2))

        self.error_ema = (

            (1 - ERROR_EMA_RATE)
            * self.error_ema

            + ERROR_EMA_RATE * loss
        )

        reset = False

        if self.policy == "frozen":

            return reset

        if self.policy in (
            "nlms_original",
            "nlms_fast"
        ):

            alpha = (
                0.20
                if self.policy == "nlms_original"
                else 1.00
            )

            self.W += (

                alpha
                * np.outer(x, error)
                / max(1.0, float(x @ x))
            )

        elif self.policy in (
            "rls",
            "rls_triggered"
        ):

            if self.cooldown > 0:

                self.cooldown -= 1

            if (

                self.policy == "rls_triggered"

                and self.error_ema
                > ERROR_THRESHOLD

                and self.cooldown == 0
            ):

                # Reduce confidence in older
                # covariance estimates without
                # erasing the predictive weights.

                self.P = (

                    np.eye(len(x))
                    * RLS_RESET_SCALE
                )

                self.cooldown = RESET_COOLDOWN
                self.error_ema = 0.0

                self.resets += 1
                reset = True

            Px = self.P @ x

            denominator = (

                RLS_FORGETTING
                + float(x @ Px)
            )

            assert denominator > 0

            gain = Px / denominator

            self.W += np.outer(
                gain, error
            )

            self.P = (

                self.P
                - np.outer(gain, Px)

            ) / RLS_FORGETTING

            # Limit floating-point asymmetry.
            self.P = (
                self.P + self.P.T
            ) / 2

        else:

            raise ValueError(self.policy)

        assert np.all(np.isfinite(self.W))
        assert np.all(np.isfinite(self.P))

        return reset


# ==========================================
# 8. PREDICT BEFORE LEARNING
# ==========================================

def evaluate(
    seed, task, model,
    noise, policy,
    X, train_y, T, targets
):

    predictor = OnlinePredictor(
        X, train_y, policy
    )

    for i, (x, target) in enumerate(
        zip(T, targets)
    ):

        predicted, scores = predictor.predict(x)

        error = (
            np.eye(4)[target]
            - scores
        )

        row = {

            "seed": seed,
            "task": task,
            "model": model,
            "noise": noise,
            "policy": policy,

            "trial": i,

            "phase": (
                "stable"
                if i < CHANGE_AT
                else "changed"
            ),

            "target": int(target),
            "prediction": predicted,

            "correct": int(
                predicted == target
            ),

            "squared_error": float(
                np.mean(error ** 2)
            )
        }

        # Outcome becomes available only
        # after the prediction is recorded.

        reset = predictor.learn(
            x, target, scores
        )

        row["covariance_reset"] = int(reset)
        row["error_ema"] = predictor.error_ema

        PREDICTIONS.append(row)


# ==========================================
# 9. ARCHITECTURE FEATURE SELECTION
# ==========================================

MODEL_MAP = {

    "CE": ("parallel", "CE"),

    "TRINITY_v1": ("parallel", "CER"),

    "TRINITY_serial": ("serial", "CER"),

    "TRINITY_gated": ("gated", "CER"),

    "TEMPLATE_CE": ("template", "CE"),

    "ORACLE_CE": ("oracle", "CE")
}


# ==========================================
# 10. MAIN EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        W, _ = ch.c2.build_reference(seed)

        W = np.asarray(W, dtype=float)

        patterns = p1.make_patterns(
            seed + 10000
        )

        encoder, memory, familiar = (
            p1.prepare_memory(
                W, seed, patterns
            )
        )

        MEMORY_INFO.append({

            "seed": seed,

            "calibration_accuracy":
                encoder.validation_accuracy,

            "memory_writes":
                memory.writes,

            "trace_count":
                len(memory.traces)
        })

        initial_memory = memory.W.copy()

        unfamiliarity_test(
            W, seed, patterns,
            encoder, memory, familiar
        )

        for task_index, task in enumerate(TASKS):

            print(
                f"\n--- {task} ---",
                flush=True
            )

            base = (
                seed * 100000
                + task_index * 1000
            )

            train, train_y = p1.make_stream(
                patterns, base + 1,
                task, True
            )

            test, test_y = p1.make_stream(
                patterns, base + 2,
                task, False
            )

            # Train exclusively on clean inputs.
            # No noisy test examples enter
            # the training procedure.

            training = {}

            for mode in PERCEPTION:

                training[mode] = collect(

                    W, seed, task, mode, 0.0,

                    train, train,

                    encoder, memory, familiar,

                    training=True
                )

            trained = {}

            for model, (mode, key) in (
                MODEL_MAP.items()
            ):

                X = training[mode][key]

                fusion = p1.Fusion(
                    X, str(BUDGET),
                    seed + 40000
                )

                trained[model] = (
                    fusion,
                    fusion.transform(X)
                )

            for noise in NOISE_LEVELS:

                noisy = corrupt(
                    test, noise, base + 3
                )

                testing = {}

                for mode in PERCEPTION:

                    testing[mode] = collect(

                        W, seed, task, mode, noise,

                        noisy, test,

                        encoder, memory, familiar
                    )

                for model, (mode, key) in (
                    MODEL_MAP.items()
                ):

                    fusion, X = trained[model]

                    T = fusion.transform(
                        testing[mode][key]
                    )

                    # Full learner comparison
                    # at clean and moderate noise.
                    # Other levels test perception
                    # using frozen prediction.

                    policies = (

                        LEARNERS

                        if noise in (0.0, 0.15)

                        else ["frozen"]
                    )

                    for policy in policies:

                        start = len(PREDICTIONS)

                        evaluate(

                            seed, task, model,

                            noise, policy,

                            X, train_y, T, test_y
                        )

                        recent = PREDICTIONS[start:]

                        stable = np.mean([

                            r["correct"]

                            for r in recent
                            if r["trial"] < CHANGE_AT
                        ])

                        late = np.mean([

                            r["correct"]

                            for r in recent
                            if r["trial"]
                            >= TEST_TRIALS - 50
                        ])

                        if policy in (
                            "frozen",
                            "rls_triggered"
                        ):

                            print(

                                f"{noise:.0%} | "
                                f"{model:16s} | "
                                f"{policy:14s} | "
                                f"Stable {stable:.2%} | "
                                f"Late {late:.2%}",

                                flush=True
                            )

        np.testing.assert_array_equal(
            memory.W, initial_memory
        )

        write_csv(

            f"predictions_seed_{seed}.csv",

            [
                r for r in PREDICTIONS
                if r["seed"] == seed
            ]
        )


# ==========================================
# 11. AGGREGATION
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
        "seed", "task", "model",
        "noise", "policy"
    ]

    groups = defaultdict(list)

    for r in PREDICTIONS:

        groups[
            tuple(r[k] for k in keys)
        ].append(r)

    seed_rows = []

    for key, records in groups.items():

        records.sort(
            key=lambda r: r["trial"]
        )

        assert len(records) == TEST_TRIALS

        segments = {

            "stable":
                records[:CHANGE_AT],

            "changed":
                records[CHANGE_AT:],

            "early_change":
                records[CHANGE_AT:CHANGE_AT + 50],

            "late_change":
                records[-50:]
        }

        for segment, rows in segments.items():

            seed_rows.append({

                **dict(zip(keys, key)),

                "segment": segment,

                "accuracy": float(np.mean([
                    r["correct"] for r in rows
                ])),

                "prediction_error": float(np.mean([
                    r["squared_error"] for r in rows
                ])),

                "resets": sum([
                    r["covariance_reset"]
                    for r in rows
                ])
            })

    groups = defaultdict(list)

    keys = keys[1:] + ["segment"]

    for r in seed_rows:

        groups[
            tuple(r[k] for k in keys)
        ].append(r)

    summary = []

    for key, rows in groups.items():

        assert len(rows) == len(SEEDS)

        values = [
            r["accuracy"] for r in rows
        ]

        summary.append({

            **dict(zip(keys, key)),

            "accuracy": float(
                np.mean(values)
            ),

            "std_accuracy": float(
                np.std(values, ddof=1)
            ),

            "prediction_error": float(np.mean([
                r["prediction_error"]
                for r in rows
            ])),

            "mean_resets": float(np.mean([
                r["resets"] for r in rows
            ]))
        })

    return seed_rows, summary


def summarize_records(rows, keys, metrics):

    groups = defaultdict(list)

    for r in rows:

        groups[
            tuple(r[k] for k in keys)
        ].append(r)

    output = []

    for key, records in groups.items():

        output.append({

            **dict(zip(keys, key)),

            "records": len(records),

            **{

                metric: float(np.mean([
                    r[metric] for r in records
                ]))

                for metric in metrics
            }
        })

    return output


# ==========================================
# 12. PREDEFINED DECISIONS
# ==========================================

def assess(seed_rows):

    lookup = {

        (
            r["seed"], r["task"],
            r["model"], r["noise"],
            r["policy"], r["segment"]
        ): r["accuracy"]

        for r in seed_rows
    }

    def scores(model, noise, policy, segment):

        return np.asarray([

            [

                lookup[(
                    seed, task,
                    model, noise,
                    policy, segment
                )]

                for task in TASKS
            ]

            for seed in SEEDS
        ])

    primary = "TRINITY_gated"

    clean = scores(
        primary, 0.0,
        "frozen", "stable"
    )

    noisy = scores(
        primary, 0.15,
        "frozen", "stable"
    )

    recovery = scores(
        primary, 0.15,
        "rls_triggered", "late_change"
    )

    old = scores(
        "TRINITY_v1", 0.15,
        "frozen", "stable"
    )

    gain = (
        noisy.mean(axis=1)
        - old.mean(axis=1)
    )

    original_adaptation = scores(
        primary, 0.15,
        "nlms_original", "late_change"
    )

    adaptation_gain = (

        recovery.mean(axis=1)

        - original_adaptation.mean(axis=1)
    )

    novel_rejection = {}

    for kind in ("distant", "related"):

        rows = [

            r for r in NOVELTY
            if r["kind"] == kind
        ]

        novel_rejection[kind] = float(

            1 - np.mean([
                r["accepted"] for r in rows
            ])
        )

    criteria = {

        "clean_preserved": bool(
            clean.mean(axis=0).min() >= 0.95
        ),

        "noise_robustness": bool(
            noisy.mean() >= 0.90
        ),

        "perception_improvement": bool(
            gain.mean() >= 0.03
            and np.sum(gain > 0) >= 4
        ),

        "late_recovery": bool(
            recovery.mean() >= 0.85
        ),

        "adaptation_improvement": bool(
            adaptation_gain.mean() >= 0.03
            and np.sum(adaptation_gain > 0) >= 4
        ),

        "distant_novelty_rejection": bool(
            novel_rejection["distant"] >= 0.95
        ),

        "related_novelty_rejection": bool(
            novel_rejection["related"] >= 0.80
        )
    }

    decision = {

        "primary_model": primary,

        "clean_accuracy": float(clean.mean()),

        "noisy_accuracy": float(noisy.mean()),

        "late_recovery": float(recovery.mean()),

        "perception_gain_pp":
            float(100 * gain.mean()),

        "adaptation_gain_pp":
            float(100 * adaptation_gain.mean()),

        "novel_rejection":
            novel_rejection,

        "criteria": criteria,

        "passed": all(criteria.values())
    }

    paired = []

    for model in MODELS:

        if model == primary:
            continue

        for noise in NOISE_LEVELS:

            a = scores(
                primary, noise,
                "frozen", "stable"
            )

            b = scores(
                model, noise,
                "frozen", "stable"
            )

            for i, seed in enumerate(SEEDS):

                for j, task in enumerate(TASKS):

                    paired.append({

                        "seed": seed,
                        "task": task,
                        "noise": noise,
                        "control": model,

                        "difference_pp": float(
                            100 * (a[i,j] - b[i,j])
                        )
                    })

    write_csv("paired.csv", paired)

    with open(
        RESULTS / "decision.json", "w"
    ) as f:

        json.dump(decision, f, indent=4)

    print(
        json.dumps(decision, indent=4),
        flush=True
    )


# ==========================================
# 13. VISUALIZATIONS
# ==========================================

def plots(summary):

    def get(
        model, task, noise,
        policy, segment
    ):

        rows = [

            r for r in summary

            if r["model"] == model
            and r["task"] == task
            and r["noise"] == noise
            and r["policy"] == policy
            and r["segment"] == segment
        ]

        assert len(rows) == 1

        return 100 * rows[0]["accuracy"]

    # A. Robustness across noise levels.

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5)
    )

    for ax, task in zip(axes, TASKS):

        for model in MODELS:

            values = [

                get(
                    model, task, noise,
                    "frozen", "stable"
                )

                for noise in NOISE_LEVELS
            ]

            ax.plot(
                np.asarray(NOISE_LEVELS) * 100,
                values,
                marker="o",
                label=model
            )

        ax.axhline(
            25, linestyle="--", color="gray"
        )

        ax.set_ylim(0, 105)
        ax.set_title(task)
        ax.set_xlabel("Sensory noise (%)")
        ax.set_ylabel("Prediction accuracy (%)")
        ax.legend(fontsize=7)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "noise_robustness.png",
        dpi=180
    )

    plt.close(fig)

    # B. Adaptation on identical features.

    for noise in (0.0, 0.15):

        fig, axes = plt.subplots(
            1, 3, figsize=(17, 5)
        )

        for ax, task in zip(axes, TASKS):

            for policy in LEARNERS:

                records = defaultdict(list)

                for r in PREDICTIONS:

                    if (

                        r["model"]
                        == "TRINITY_gated"

                        and r["task"] == task
                        and r["noise"] == noise
                        and r["policy"] == policy
                    ):

                        records[
                            r["trial"]
                        ].append(r["correct"])

                y = np.asarray([

                    np.mean(records[i])

                    for i in range(TEST_TRIALS)
                ])

                window = 20

                smooth = np.convolve(

                    y,

                    np.ones(window) / window,

                    mode="valid"
                )

                ax.plot(

                    np.arange(
                        window - 1, TEST_TRIALS
                    ),

                    100 * smooth,

                    label=policy
                )

            ax.axvline(
                CHANGE_AT,
                color="black",
                linestyle=":"
            )

            ax.set_ylim(0, 105)
            ax.set_title(task)
            ax.set_xlabel("Prediction trial")
            ax.set_ylabel("Rolling accuracy (%)")
            ax.legend(fontsize=7)

        fig.tight_layout()

        fig.savefig(

            RESULTS /
            f"adaptation_noise_{int(noise*100)}.png",

            dpi=180
        )

        plt.close(fig)

    # C. Quality of forwarded sensory input.

    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in PERCEPTION:

        values = []

        for noise in NOISE_LEVELS:

            rows = [

                r for r in PERCEPTIONS

                if r["mode"] == mode
                and r["noise"] == noise
            ]

            values.append(100 * np.mean([

                r["exact_forwarded"]
                for r in rows
            ]))

        ax.plot(
            np.asarray(NOISE_LEVELS) * 100,
            values,
            marker="o",
            label=mode
        )

    ax.set_ylim(0, 105)
    ax.set_xlabel("Sensory noise (%)")
    ax.set_ylabel("Exact sensory reconstruction (%)")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS / "perception_quality.png",
        dpi=180
    )

    plt.close(fig)

    # D. Unfamiliarity acceptance.

    fig, ax = plt.subplots(figsize=(8, 6))

    kinds = ["distant", "related"]

    values = [

        100 * np.mean([

            r["accepted"]
            for r in NOVELTY
            if r["kind"] == kind
        ])

        for kind in kinds
    ]

    ax.bar(kinds, values)
    ax.set_ylim(0, 105)

    ax.set_ylabel(
        "False acceptance of unfamiliar inputs (%)"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "unfamiliarity.png",
        dpi=180
    )

    plt.close(fig)


# ==========================================
# 14. SELF-TESTS
# ==========================================

def self_test():

    p1.self_test()

    rng = np.random.default_rng(42)

    memory = p1.AssociativeMemory()

    pattern = rng.choice(
        [-1.0, 1.0], size=N
    )

    memory.storkey(pattern)

    noisy = pattern.copy()
    noisy[:8] *= -1

    result, accepted, _, distance = (
        gated_reconstruction(
            memory, noisy
        )
    )

    assert accepted
    assert np.all(result == pattern)

    assert np.isclose(
        distance, 8 / N
    )

    # Noise-free input must remain unchanged.

    np.testing.assert_array_equal(
        corrupt(
            pattern, 0.0, 42
        ),
        pattern
    )

    # Check all online learning mechanisms.

    labels = np.tile(
        np.arange(4), 100
    )

    X = np.column_stack((
        np.eye(4)[labels],
        np.ones(len(labels))
    ))

    for policy in LEARNERS:

        learner = OnlinePredictor(
            X, labels, policy
        )

        x = X[0]

        initial_weights = learner.W.copy()

        _, scores = learner.predict(x)

        old_loss = np.linalg.norm(
            np.eye(4)[1] - scores
        )

        learner.learn(x, 1, scores)

        _, scores = learner.predict(x)

        new_loss = np.linalg.norm(
            np.eye(4)[1] - scores
        )

        if policy == "frozen":

            np.testing.assert_array_equal(
                learner.W,
                initial_weights
            )

        else:

            assert new_loss < old_loss

        np.testing.assert_allclose(
            learner.P,
            learner.P.T,
            atol=1e-10
        )

    # RLS with lambda = 1 must reproduce
    # a batch least-squares update when
    # initialized from the same prior.

    A = rng.normal(size=(50, 8))
    Y = rng.normal(size=(50, 4))

    P = np.eye(8)
    W = np.zeros((8, 4))

    for x, y in zip(A, Y):

        Px = P @ x
        k = Px / (1 + x @ Px)

        W += np.outer(
            k, y - x @ W
        )

        P -= np.outer(k, Px)

    expected = np.linalg.solve(

        np.eye(8) + A.T @ A,

        A.T @ Y
    )

    np.testing.assert_allclose(
        W, expected, atol=1e-10
    )

    print(
        "Perception, causal prediction, "
        "online learning and RLS "
        "mathematical validation passed."
    )


# ==========================================
# 15. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== PREDICTION-0002 VALIDATION ===")

    self_test()

    config = {

        "experiment": "PREDICTION-0002",

        "architecture": "TRINITY-v0.2",

        "seeds": SEEDS,
        "tasks": TASKS,
        "models": MODELS,
        "perception_modes": PERCEPTION,
        "learners": LEARNERS,

        "noise_levels": NOISE_LEVELS,

        "decoder_budget": BUDGET,

        "alignment_threshold":
            ALIGNMENT_THRESHOLD,

        "distance_threshold":
            DISTANCE_THRESHOLD,

        "rls_forgetting":
            RLS_FORGETTING,

        "rls_reset_scale":
            RLS_RESET_SCALE,

        "error_ema_rate":
            ERROR_EMA_RATE,

        "error_threshold":
            ERROR_THRESHOLD,

        "reset_cooldown":
            RESET_COOLDOWN,

        "train_trials": TRAIN_TRIALS,
        "test_trials": TEST_TRIALS,
        "change_at": CHANGE_AT
    }

    with open(
        Path(__file__).parent / "config.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    experiment()

    keys = [

        "seed", "task", "model",
        "noise", "policy", "trial"
    ]

    assert len({

        tuple(r[k] for k in keys)

        for r in PREDICTIONS

    }) == len(PREDICTIONS)

    assert len(PREDICTIONS) == 351000

    seed_rows, summary = summarize()

    write_csv(
        "predictions.csv", PREDICTIONS
    )

    write_csv(
        "perceptions.csv", PERCEPTIONS
    )

    write_csv(
        "unfamiliarity.csv", NOVELTY
    )

    write_csv(
        "timings.csv", TIMINGS
    )

    write_csv(
        "memory_info.csv", MEMORY_INFO
    )

    write_csv(
        "seed_summary.csv", seed_rows
    )

    write_csv(
        "summary.csv", summary
    )

    write_csv(

        "perception_summary.csv",

        summarize_records(

            PERCEPTIONS,

            ["seed", "task", "mode", "noise"],

            [
                "input_accuracy",
                "encoded_accuracy",
                "retrieved_accuracy",
                "forwarded_accuracy",
                "exact_forwarded",
                "gate_accepted"
            ]
        )
    )

    write_csv(

        "unfamiliarity_summary.csv",

        summarize_records(

            NOVELTY,

            ["seed", "kind"],

            [
                "accepted",
                "changed_by_gate",
                "forwarded_accuracy",
                "familiarity",
                "distance"
            ]
        )
    )

    print("\n=== DECISION CRITERIA ===")

    assess(seed_rows)
    plots(summary)

    print(
        "\nPrediction records:",
        len(PREDICTIONS)
    )

    print(
        "Perception records:",
        len(PERCEPTIONS)
    )

    print(
        "Unfamiliarity records:",
        len(NOVELTY)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print("PREDICTION-0002 completed.")


if __name__ == "__main__":

    main()
