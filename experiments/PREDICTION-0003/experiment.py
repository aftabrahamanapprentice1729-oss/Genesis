
from pathlib import Path
from collections import defaultdict
import argparse
import importlib.util
import sys
import time
import csv
import json

import numpy as np


# ==========================================
# 1. EXECUTION CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "prediction2",
    ROOT / "experiments"
    / "PREDICTION-0002" / "experiment.py"
)

p2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p2
spec.loader.exec_module(p2)

p1 = p2.p1
ch = p2.ch

N = 64
K = 5

NOISE = 0.15
RANDOM_EVENT = 0.20

ALIGNMENT = 0.80
CONTEXT_DISTANCE = 0.125

BUDGET = 128

PRESETS = {

    "pilot": {
        "seeds": [160],
        "train": 240,
        "test": 240,
        "probes": 32,
        "seconds": 30
    },

    "standard": {
        "seeds": [162, 163, 164, 165, 166],
        "train": 400,
        "test": 300,
        "probes": 96,
        "seconds": 180
    },

    "extended": {
        "seeds": [
            162, 163, 164, 165,
            166, 167, 168
        ],
        "train": 600,
        "test": 400,
        "probes": 192,
        "seconds": 300
    }
}

MODES = [
    "raw",
    "single_gated",
    "majority",
    "contextual"
]

POLICIES = [
    "frozen",
    "nlms_original",
    "rls_triggered"
]


class BudgetExceeded(Exception):
    pass


class RuntimeBudget:

    def __init__(self, seconds):

        self.start = time.perf_counter()
        self.limit = seconds

    def elapsed(self):

        return time.perf_counter() - self.start

    def check(self):

        if self.elapsed() >= self.limit:

            raise BudgetExceeded(
                f"Runtime budget of "
                f"{self.limit}s reached."
            )


# ==========================================
# 2. SENSORY EVIDENCE
# ==========================================

def bipolar(x):

    return np.where(
        x >= 0, 1, -1
    ).astype(np.int8)


def repeated_observations(
    patterns, noise, rng,
    persistent=False
):

    patterns = np.asarray(
        patterns, dtype=np.int8
    )

    shape = (len(patterns), K, N)

    if persistent:

        mask = (
            rng.random(
                (len(patterns), 1, N)
            ) < noise
        )

        mask = np.broadcast_to(
            mask, shape
        )

    else:

        mask = rng.random(shape) < noise

    return np.where(

        mask,

        -patterns[:, None, :],

        patterns[:, None, :]

    ).astype(np.int8)


def majority(observations):

    return bipolar(
        observations.sum(axis=1)
    )


# ==========================================
# 3. VECTORIZED STORKEY RETRIEVAL
# ==========================================

def retrieve_batch(memory, cues):

    cues = np.asarray(
        cues, dtype=float
    )

    state = cues.copy()

    for _ in range(p1.RETRIEVAL_STEPS):

        state = bipolar(

            state @ memory.W.T

            + p1.CUE_GAIN * cues
        )

    return state


def alignment_batch(M, x):

    x = np.asarray(x, dtype=float)

    h = x @ M.T

    numerator = np.sum(
        x * h, axis=1
    )

    denominator = (

        np.linalg.norm(x, axis=1)

        * np.linalg.norm(h, axis=1)
    )

    return np.clip(

        numerator
        / np.maximum(denominator, 1e-12),

        -1.0, 1.0
    )


def gate(memory, cues, threshold):

    recalled = retrieve_batch(
        memory, cues
    )

    familiarity = alignment_batch(
        memory.W, recalled
    )

    distance = np.mean(
        recalled != cues, axis=1
    )

    accepted = (

        (familiarity >= ALIGNMENT)

        & (distance <= threshold)
    )

    forwarded = np.where(

        accepted[:, None],

        recalled,

        cues
    )

    return {

        "forwarded": forwarded,

        "accepted": accepted,

        "familiarity": familiarity,

        "distance": distance,

        "recalled": recalled
    }


# ==========================================
# 4. NATIVE RATE ENCODING
# ==========================================

def rate_encode(
    W, seed, encoder,
    observations, budget
):

    brain = ch.NativeNetwork(
        W, "RATE-S63", seed
    )

    count = len(observations)

    raw = np.empty(
        (count, K, N), dtype=float
    )

    for i in range(count):

        if i % 16 == 0:
            budget.check()

        for j in range(K):

            raw[i, j] = brain.observe(

                observations[i, j]

            )["raw"]

    # Apply the calibrated sensory
    # encoder to the entire array at once.

    flat = raw.reshape(-1, N)

    encoded = bipolar(

        encoder.features(flat)
        @ encoder.W
    )

    return (

        raw,

        encoded.reshape(count, K, N)
    )


def perception(
    W, seed, encoder, memory,
    observations, budget
):

    raw, encoded = rate_encode(

        W, seed, encoder,
        observations, budget
    )

    single = gate(

        memory,

        encoded[:, 0],

        p2.DISTANCE_THRESHOLD
    )

    accumulated = majority(encoded)

    context = gate(

        memory,

        accumulated,

        CONTEXT_DISTANCE
    )

    modes = {

        "raw":
            observations[:, 0].copy(),

        "single_gated":
            single["forwarded"],

        "majority":
            accumulated,

        "contextual":
            context["forwarded"]
    }

    return {

        "modes": modes,

        "single": single,

        "context": context,

        "raw_rate": raw[:, 0],

        "mean_rate": raw.mean(axis=1),

        "accumulated": accumulated
    }


# ==========================================
# 5. TEMPLATE MATCHING CONTROL
# ==========================================

def template_control(cues, templates):

    templates = np.asarray(templates)

    distances = np.mean(

        cues[:, None, :]

        != templates[None, :, :],

        axis=2
    )

    nearest = distances.argmin(axis=1)

    minimum = distances.min(axis=1)

    unique = (

        (distances == minimum[:, None])

        .sum(axis=1) == 1
    )

    accepted = (

        unique

        & (minimum <= CONTEXT_DISTANCE)
    )

    forwarded = np.where(

        accepted[:, None],

        templates[nearest],

        cues
    )

    return forwarded, accepted


# ==========================================
# 6. NOISE VERSUS NOVELTY
# ==========================================

def novelty_patterns(
    patterns, kind, count, rng
):

    ids = rng.integers(
        0, 4, size=count
    )

    result = patterns[ids].copy()

    if kind == "familiar":

        return result

    if kind == "related":

        for i in range(count):

            changed = rng.choice(

                N, size=12,
                replace=False
            )

            result[i, changed] *= -1

        return result

    if kind == "distant":

        for i in range(count):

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

                    result[i] = p
                    break

        return result

    raise ValueError(kind)


def perception_test(

    W, seed, patterns,

    encoder, memory, count,

    budget
):

    rng = np.random.default_rng(
        seed + 61000
    )

    templates = [

        p for p, stored in zip(

            memory.traces,

            memory.consolidated
        )

        if stored
    ]

    rows = []

    # The final case deliberately violates
    # the independent-noise assumption.

    conditions = [

        ("familiar", 0.15, False),

        ("familiar", 0.25, False),

        ("related", 0.15, False),

        ("distant", 0.15, False),

        ("familiar", 0.15, True),

        ("related", 0.15, True)
    ]

    for kind, noise, persistent in conditions:

        budget.check()

        truth = novelty_patterns(

            patterns, kind, count, rng
        )

        observations = repeated_observations(

            truth, noise, rng,

            persistent=persistent
        )

        result = perception(

            W, seed, encoder,
            memory, observations, budget
        )

        forwarded, accepted = template_control(

            result["accumulated"],

            templates
        )

        controls = {

            "single_gated": (

                result["modes"]["single_gated"],

                result["single"]["accepted"]
            ),

            "contextual": (

                result["modes"]["contextual"],

                result["context"]["accepted"]
            ),

            "majority": (

                result["modes"]["majority"],

                np.zeros(count, dtype=bool)
            ),

            "template": (
                forwarded, accepted
            )
        }

        for name, (output, accept) in (
            controls.items()
        ):

            exact = np.all(

                output == truth, axis=1
            )

            rows.append({

                "seed": seed,

                "kind": kind,

                "noise": noise,

                "persistent_noise":
                    int(persistent),

                "mode": name,

                "samples": count,

                "accepted": float(
                    accept.mean()
                ),

                "bit_accuracy": float(
                    np.mean(output == truth)
                ),

                "exact_accuracy": float(
                    exact.mean()
                ),

                "wrong_accepted": float(
                    np.mean(accept & ~exact)
                )
            })

    return rows


# ==========================================
# 7. CONTINUOUS PREDICTIVE WORLD
# ==========================================

def make_world(seed, count, changing):

    rng = np.random.default_rng(seed)

    # Three initial observations.
    ids = np.empty(count + 3, dtype=int)

    ids[:3] = rng.integers(
        0, 4, size=3
    )

    oracle = np.empty(count, dtype=int)

    change = count // 2

    for i in range(count):

        t = i + 3

        # Hidden nonlinear temporal rule:
        # next event depends on the most
        # recent and third-most recent event.

        expected = ids[t-1] ^ ids[t-3]

        if changing and i >= change:

            expected ^= 3

        oracle[i] = expected

        if rng.random() < RANDOM_EVENT:

            ids[t] = rng.integers(4)

        else:

            ids[t] = expected

    return ids, oracle


# ==========================================
# 8. CACHED NEURAL TRAJECTORIES
# ==========================================

def neural_features(
    W, seed, forwarded, budget, cache
):

    # Identical ordered input streams
    # produce identical frozen trajectories.

    key = (
        forwarded.shape,
        forwarded.tobytes()
    )

    if key in cache:

        return cache[key], True

    chronos = ch.ControlledNetwork(

        W, "ROT-M128", seed
    )

    equinox = ch.NativeNetwork(

        W, "EQUINOX-S63", seed
    )

    count = len(forwarded)

    X = np.empty(
        (count, 256), dtype=float
    )

    for i, pattern in enumerate(forwarded):

        if i % 16 == 0:
            budget.check()

        X[i, :128] = chronos.observe(

            pattern

        )["state"]

        X[i, 128:] = equinox.observe(

            pattern

        )["raw"]

    assert np.all(np.isfinite(X))

    cache[key] = X

    return X, False


def history_features(ids):

    # Privileged diagnostic baseline:
    # receives exact observed symbol identities,
    # but NEVER the next outcome.

    a = np.eye(4)[ids[2:-1]]
    b = np.eye(4)[ids[:-3]]

    interactions = (

        a[:, :, None]
        * b[:, None, :]

    ).reshape(len(a), 16)

    return np.column_stack((
        a, b, interactions
    ))


def collect_world(

    W, seed, patterns,
    encoder, memory,

    ids, noise, rng,

    budget, cache
):

    observations = repeated_observations(

        patterns[ids], noise, rng
    )

    result = perception(

        W, seed, encoder,
        memory, observations, budget
    )

    features = {}
    reused = 0

    # Different learners reuse these same
    # chronological neural features.

    for mode in MODES:

        forwarded = result["modes"][mode]

        ce, hit = neural_features(

            W, seed, forwarded,
            budget, cache
        )

        reused += int(hit)

        rate = (

            result["raw_rate"]

            if mode in (
                "raw", "single_gated"
            )

            else result["mean_rate"]
        )

        fused = np.column_stack((

            ce,

            rate,

            forwarded
        ))

        # State at t predicts t+1.
        # No future input enters this state.

        features[mode] = fused[2:-1]

        if mode == "contextual":

            features["contextual_CE"] = (
                ce[2:-1]
            )

    features["history_nl"] = (

        history_features(ids)
    )

    for X in features.values():

        assert len(X) == len(ids) - 3

    return features, reused


# ==========================================
# 9. CONTINUOUS ONLINE PREDICTION
# ==========================================

def predictive_evaluation(

    seed, model, policy,

    X, y_train,

    T, y_test,

    oracle, budget
):

    learner = p2.OnlinePredictor(

        X, y_train, policy
    )

    count = len(T)

    predicted = np.empty(
        count, dtype=np.int8
    )

    loss = np.empty(count)

    resets = np.zeros(
        count, dtype=np.int8
    )

    for i, (x, target) in enumerate(

        zip(T, y_test)
    ):

        if i % 32 == 0:
            budget.check()

        prediction, scores = (
            learner.predict(x)
        )

        predicted[i] = prediction

        error = (

            np.eye(4)[target]

            - scores
        )

        loss[i] = np.mean(error ** 2)

        # The learner updates only
        # AFTER the prediction is made.

        resets[i] = learner.learn(

            x, target, scores
        )

    correct = predicted == y_test

    rule_correct = predicted == oracle

    change = count // 2

    tail = min(50, change)

    return {

        "seed": seed,

        "model": model,

        "policy": policy,

        "stable_accuracy": float(
            correct[:change].mean()
        ),

        "changed_accuracy": float(
            correct[change:].mean()
        ),

        "early_recovery": float(
            correct[change:change+tail].mean()
        ),

        "late_recovery": float(
            correct[-tail:].mean()
        ),

        "late_rule_accuracy": float(
            rule_correct[-tail:].mean()
        ),

        "oracle_stable": float(
            np.mean(
                oracle[:change]
                == y_test[:change]
            )
        ),

        "oracle_late": float(
            np.mean(
                oracle[-tail:]
                == y_test[-tail:]
            )
        ),

        "prediction_error": float(
            loss.mean()
        ),

        "resets": int(resets.sum())
    }


# ==========================================
# 10. ONE COMPLETE SEED
# ==========================================

def run_seed(seed, config, budget):

    start = time.perf_counter()

    budget.check()

    W, _ = ch.c2.build_reference(seed)

    W = np.asarray(W, dtype=float)

    patterns = p1.make_patterns(
        seed + 10000
    )

    encoder, memory, _ = p1.prepare_memory(

        W, seed, patterns
    )

    initial_memory = memory.W.copy()

    probes = perception_test(

        W, seed, patterns,

        encoder, memory,

        config["probes"], budget
    )

    train_ids, _ = make_world(

        seed + 71000,

        config["train"],

        changing=False
    )

    test_ids, oracle = make_world(

        seed + 72000,

        config["test"],

        changing=True
    )

    cache = {}

    # Clean training.
    train, hits_a = collect_world(

        W, seed, patterns,

        encoder, memory,

        train_ids, 0.0,

        np.random.default_rng(
            seed + 73000
        ),

        budget, cache
    )

    # Noisy continuous evaluation.
    test, hits_b = collect_world(

        W, seed, patterns,

        encoder, memory,

        test_ids, NOISE,

        np.random.default_rng(
            seed + 74000
        ),

        budget, cache
    )

    y_train = train_ids[3:]
    y_test = test_ids[3:]

    predictions = []

    for model in train:

        budget.check()

        fusion = p1.Fusion(

            train[model],

            str(BUDGET),

            seed + 40000
        )

        X = fusion.transform(
            train[model]
        )

        T = fusion.transform(
            test[model]
        )

        for policy in POLICIES:

            row = predictive_evaluation(

                seed, model, policy,

                X, y_train,

                T, y_test,

                oracle, budget
            )

            predictions.append(row)

            print(

                f"{model:16s} | "
                f"{policy:15s} | "
                f"Stable "
                f"{row['stable_accuracy']:.1%} | "
                f"Late "
                f"{row['late_recovery']:.1%}",

                flush=True
            )

    np.testing.assert_array_equal(

        memory.W, initial_memory
    )

    timing = {

        "seed": seed,

        "seconds":
            time.perf_counter() - start,

        "unique_neural_trajectories":
            len(cache),

        "reused_trajectories":
            hits_a + hits_b
    }

    return probes, predictions, timing


# ==========================================
# 11. COMPACT RESULT STORAGE
# ==========================================

def write_csv(path, rows):

    if not rows:
        return

    # Atomic replacement prevents a
    # partially written result file.

    temp = path.with_suffix(".tmp")

    with open(temp, "w", newline="") as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def summarize(rows, keys, metrics):

    groups = defaultdict(list)

    for row in rows:

        key = tuple(
            row[k] for k in keys
        )

        groups[key].append(row)

    output = []

    for key, records in groups.items():

        result = dict(zip(keys, key))

        result["seeds"] = len(records)

        for metric in metrics:

            values = np.asarray([

                r[metric] for r in records
            ])

            result[metric] = float(
                values.mean()
            )

            result[metric + "_std"] = (

                float(values.std(ddof=1))

                if len(values) > 1

                else 0.0
            )

        output.append(result)

    return output


# ==========================================
# 12. PREDEFINED ENGINEERING CRITERIA
# ==========================================

def assess(probes, predictions, seeds):

    def perception_score(
        kind, mode, metric,
        noise=0.15, persistent=0
    ):

        return np.asarray([

            r[metric]

            for r in probes

            if r["kind"] == kind

            and r["mode"] == mode

            and r["noise"] == noise

            and r["persistent_noise"]
            == persistent
        ])

    def prediction_score(
        model, policy, metric
    ):

        return np.asarray([

            r[metric]

            for r in predictions

            if r["model"] == model

            and r["policy"] == policy
        ])

    familiar = perception_score(

        "familiar", "contextual",

        "exact_accuracy"
    )

    related = 1 - perception_score(

        "related", "contextual",

        "accepted"
    )

    old_related = 1 - perception_score(

        "related", "single_gated",

        "accepted"
    )

    distant = 1 - perception_score(

        "distant", "contextual",

        "accepted"
    )

    stable = prediction_score(

        "contextual", "frozen",

        "stable_accuracy"
    )

    raw = prediction_score(

        "raw", "frozen",

        "stable_accuracy"
    )

    majority_only = prediction_score(

        "majority", "frozen",

        "stable_accuracy"
    )

    recovery = prediction_score(

        "contextual", "rls_triggered",

        "late_recovery"
    )

    original = prediction_score(

        "contextual", "nlms_original",

        "late_recovery"
    )

    oracle = prediction_score(

        "contextual", "rls_triggered",

        "oracle_late"
    )

    minimum_wins = int(
        np.ceil(0.8 * len(seeds))
    )

    criteria = {

        "familiar_reconstruction": bool(
            familiar.mean() >= 0.90
        ),

        "related_novelty_rejection": bool(
            related.mean() >= 0.80
        ),

        "distant_novelty_rejection": bool(
            distant.mean() >= 0.95
        ),

        "context_improvement": bool(

            (related - old_related).mean()
            >= 0.10

            and np.sum(
                related > old_related
            ) >= minimum_wins
        ),

        "continuous_prediction": bool(
            stable.mean() >= 0.70
        ),

        "prediction_gain_vs_raw": bool(

            (stable - raw).mean() >= 0.03

            and np.sum(
                stable > raw
            ) >= minimum_wins
        ),

        "adaptive_recovery": bool(

            recovery.mean() >= 0.70

            and recovery.mean()
            >= oracle.mean() - 0.10
        )
    }

    return {

        "completed_seeds": seeds,

        "familiar_exact":
            float(familiar.mean()),

        "related_rejection":
            float(related.mean()),

        "distant_rejection":
            float(distant.mean()),

        "stable_prediction":
            float(stable.mean()),

        "late_recovery":
            float(recovery.mean()),

        "oracle_late":
            float(oracle.mean()),

        "gain_vs_raw_pp":
            float(
                100 * (stable - raw).mean()
            ),

        "gain_vs_majority_pp":
            float(
                100
                * (stable-majority_only).mean()
            ),

        "adaptation_gain_pp":
            float(
                100
                * (recovery-original).mean()
            ),

        "criteria": criteria,

        "preliminary_pass":
            all(criteria.values())
    }


# ==========================================
# 13. VALIDATION
# ==========================================

def self_test():

    rng = np.random.default_rng(42)

    p = rng.choice(
        [-1, 1], size=(2, N)
    ).astype(np.int8)

    clean = repeated_observations(

        p, 0.0, rng
    )

    np.testing.assert_array_equal(

        majority(clean), p
    )

    damaged = clean.copy()

    # Two corrupted observations cannot
    # overrule three clean observations.

    damaged[:, :2, :10] *= -1

    np.testing.assert_array_equal(

        majority(damaged), p
    )

    memory = p1.AssociativeMemory()

    memory.storkey(
        p[0].astype(float)
    )

    noisy = p[0].copy()
    noisy[:4] *= -1

    batch = retrieve_batch(

        memory,

        noisy[None, :]
    )

    np.testing.assert_array_equal(

        batch[0],

        memory.recall(
            noisy.astype(float)
        )
    )

    np.testing.assert_array_equal(

        batch[0], p[0]
    )

    ids, oracle = make_world(

        42, 100, True
    )

    assert len(ids) == 103

    assert len(oracle) == 100

    assert len(
        history_features(ids)
    ) == 100

    for i in range(100):

        expected = ids[i+2] ^ ids[i]

        if i >= 50:
            expected ^= 3

        assert oracle[i] == expected

    print(

        "Evidence accumulation, batch retrieval, "
        "world rules and causal indexing passed.",

        flush=True
    )


# ==========================================
# 14. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--mode",

        choices=list(PRESETS),

        default="pilot"
    )

    parser.add_argument(

        "--max-seconds",

        type=float,

        default=None
    )

    args = parser.parse_args()

    config = PRESETS[args.mode].copy()

    if args.max_seconds is not None:

        if args.max_seconds <= 0:

            parser.error(
                "--max-seconds must be positive"
            )

        config["seconds"] = args.max_seconds

    results = (

        Path(__file__).parent

        / "results" / args.mode
    )

    results.mkdir(
        parents=True, exist_ok=True
    )

    # Remove stale result files so that
    # a budget stop cannot be confused
    # with a completed previous run.

    for name in (

        "perception.csv",

        "prediction.csv",

        "perception_summary.csv",

        "prediction_summary.csv",

        "timings.csv",

        "decision.json"
    ):

        path = results / name

        if path.exists():
            path.unlink()

    with open(
        results / "config.json", "w"
    ) as f:

        json.dump({

            **config,

            "mode": args.mode,

            "observations_per_event": K,

            "noise": NOISE,

            "random_event": RANDOM_EVENT,

            "alignment": ALIGNMENT,

            "context_distance":
                CONTEXT_DISTANCE,

            "decoder_budget": BUDGET

        }, f, indent=4)

    budget = RuntimeBudget(
        config["seconds"]
    )

    self_test()

    probes = []
    predictions = []
    timings = []

    completed = []

    stopped = False

    for seed in config["seeds"]:

        print(

            f"\n=== SEED {seed} ===",

            flush=True
        )

        try:

            a, b, c = run_seed(

                seed, config, budget
            )

        except BudgetExceeded as e:

            print(str(e), flush=True)

            stopped = True

            # Only completed seeds enter
            # the aggregate analysis.

            break

        probes.extend(a)
        predictions.extend(b)
        timings.append(c)
        completed.append(seed)

        write_csv(

            results / "perception.csv",

            probes
        )

        write_csv(

            results / "prediction.csv",

            predictions
        )

        write_csv(

            results / "timings.csv",

            timings
        )

        print(

            f"Seed runtime: "
            f"{c['seconds']:.2f}s | "

            f"Cached trajectories reused: "
            f"{c['reused_trajectories']}",

            flush=True
        )

    decision = {

        "mode": args.mode,

        "completed_seeds": completed,

        "requested_seeds":
            config["seeds"],

        "budget_stopped": stopped,

        "elapsed_seconds":
            budget.elapsed()
    }

    if completed:

        decision.update(

            assess(
                probes,
                predictions,
                completed
            )
        )

        write_csv(

            results / "perception_summary.csv",

            summarize(

                probes,

                [
                    "kind", "noise",
                    "persistent_noise",
                    "mode"
                ],

                [
                    "accepted",
                    "bit_accuracy",
                    "exact_accuracy",
                    "wrong_accepted"
                ]
            )
        )

        write_csv(

            results / "prediction_summary.csv",

            summarize(

                predictions,

                ["model", "policy"],

                [
                    "stable_accuracy",
                    "changed_accuracy",
                    "early_recovery",
                    "late_recovery",
                    "late_rule_accuracy",
                    "oracle_stable",
                    "oracle_late",
                    "prediction_error",
                    "resets"
                ]
            )
        )

    decision["formal_evaluation_complete"] = (

        args.mode != "pilot"

        and completed == config["seeds"]
    )

    decision["passed"] = bool(

        decision["formal_evaluation_complete"]

        and decision.get(
            "preliminary_pass", False
        )
    )

    with open(
        results / "decision.json", "w"
    ) as f:

        json.dump(
            decision, f, indent=4
        )

    print("\n=== DECISION ===")

    print(
        json.dumps(decision, indent=4)
    )

    print(

        f"\nTotal measured runtime: "
        f"{budget.elapsed():.2f}s"
    )


if __name__ == "__main__":

    main()
