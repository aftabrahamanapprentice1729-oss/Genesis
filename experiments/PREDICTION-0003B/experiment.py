
from pathlib import Path
import argparse
import importlib.util
import sys
import copy
import json
import time

import numpy as np


# ==========================================
# 1. IMPORT EXISTING GENESIS SYSTEMS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "prediction3",
    ROOT / "experiments"
    / "PREDICTION-0003" / "experiment.py"
)

p3 = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = p3
spec.loader.exec_module(p3)

p2 = p3.p2
p1 = p3.p1
ch = p3.ch

N = 64

PRESETS = {
    "pilot": {
        "seeds": [170],
        "train": 400,
        "test": 240,
        "seconds": 15
    },
    "standard": {
        "seeds": list(range(172, 177)),
        "train": 1200,
        "test": 400,
        "seconds": 90
    },
    "extended": {
        "seeds": list(range(172, 179)),
        "train": 1600,
        "test": 600,
        "seconds": 180
    }
}

POLICIES = [
    "frozen",
    "nlms_original",
    "rls",
    "rls_triggered"
]

NOISE = 0.15
PCA_COMPONENTS = 12


# ==========================================
# 2. SHARED NEURAL TRAJECTORIES
# ==========================================

def collect(
    W, seed, patterns,
    encoder, memory,
    ids, noise, rng,
    budget, cache,
    clean_reference=False
):

    truth = patterns[ids]

    observations = p3.repeated_observations(
        truth, noise, rng
    )

    result = p3.perception(
        W, seed, encoder, memory,
        observations, budget
    )

    forwarded = (
        truth if clean_reference
        else result["modes"]["contextual"]
    )

    forwarded = np.asarray(
        forwarded, dtype=np.int8
    )

    ce, cached = p3.neural_features(
        W, seed, forwarded,
        budget, cache
    )

    C = ce[2:-1, :128]
    E = ce[2:-1, 128:]

    R = np.column_stack((
        result["mean_rate"],
        forwarded
    ))[2:-1]

    exact = np.all(
        forwarded == truth, axis=1
    )

    # All labels below describe events
    # already observed by time t.

    labels = {
        "current": ids[2:-1],
        "lag2": ids[:-3],
        "xor": ids[2:-1] ^ ids[:-3]
    }

    assert len(C) == len(ids) - 3

    return {
        "C": C,
        "E": E,
        "R": R,
        "CE": np.column_stack((C, E)),
        "CER": np.column_stack((C, E, R)),
        "history": p3.history_features(ids),
        "labels": labels,
        "cached": cached,
        "perception_exact": float(exact.mean()),
        "perception_bits": float(
            np.mean(forwarded == truth)
        ),
        "both_relevant_events_exact": float(
            np.mean(exact[2:-1] & exact[:-3])
        ),
        "contextual_exact": float(
            np.mean(
                np.all(
                    result["modes"]["contextual"]
                    == truth,
                    axis=1
                )
            )
        )
    }


# ==========================================
# 3. DIAGNOSTIC DECODERS
# ==========================================

class Head:

    def __init__(self, X, y, seed):

        self.fusion = p1.Fusion(
            X, "full", seed
        )

        Z = self.fusion.transform(X)

        self.predictor = p1.Predictor(Z, y)

    def scores(self, X):

        Z = self.fusion.transform(X)

        return Z @ self.predictor.W

    def predict(self, X):

        return self.scores(X).argmax(axis=1)


def fit_probes(train, split, seed):

    heads = {}

    specifications = [
        ("C", "current"),
        ("C", "lag2"),
        ("E", "current"),
        ("E", "lag2"),
        ("E", "xor"),
        ("CE", "xor")
    ]

    for branch, label in specifications:

        heads[(branch, label)] = Head(
            train[branch][:split],
            train["labels"][label][:split],
            seed
        )

    return heads


def probe_results(seed, condition, heads, test):

    rows = []

    half = len(test["C"]) // 2

    for (branch, label), head in heads.items():

        prediction = head.predict(test[branch])

        correct = (
            prediction == test["labels"][label]
        )

        rows.append({
            "seed": seed,
            "condition": condition,
            "branch": branch,
            "target": label,
            "stable_accuracy": float(
                correct[:half].mean()
            ),
            "all_accuracy": float(
                correct.mean()
            )
        })

    return rows


# ==========================================
# 4. PRINCIPAL COMPONENT COMPRESSION
# ==========================================

class PCA:

    def __init__(self, X, components):

        self.mean = X.mean(axis=0)

        self.std = np.where(
            X.std(axis=0) > 1e-8,
            X.std(axis=0),
            1.0
        )

        Z = np.clip(
            (X - self.mean) / self.std,
            -8.0, 8.0
        )

        _, singular, Vt = np.linalg.svd(
            Z, full_matrices=False
        )

        self.V = Vt[:components].T

        self.scale = np.maximum(
            singular[:components]
            / np.sqrt(len(X)),
            1e-6
        )

    def transform(self, X):

        Z = np.clip(
            (X - self.mean) / self.std,
            -8.0, 8.0
        )

        return np.clip(
            (Z @ self.V) / self.scale,
            -6.0, 6.0
        )


# ==========================================
# 5. NONLINEAR FEATURE INTEGRATION
# ==========================================

def quadratic_features(X):

    i, j = np.triu_indices(X.shape[1])

    products = X[:, i] * X[:, j]

    return np.column_stack((X, products))


def factorized_features(data, heads):

    # Learned estimates of past events.
    # These are NOT the true test labels.

    past = heads[("C", "lag2")].scores(
        data["C"]
    )

    present = heads[("E", "current")].scores(
        data["E"]
    )

    past = np.clip(past, -2.0, 2.0)
    present = np.clip(present, -2.0, 2.0)

    products = (
        past[:, :, None]
        * present[:, None, :]
    ).reshape(len(past), 16)

    # No XOR formula is supplied
    # to the prediction learner.

    return np.column_stack((
        past, present, products
    ))


def make_feature_sets(
    data, pca_c, pca_e, heads
):

    compressed = np.column_stack((
        pca_c.transform(data["C"]),
        pca_e.transform(data["E"])
    ))

    return {
        "CER_linear128": data["CER"],
        "CER_linear_full": data["CER"],

        "CE_linear128": data["CE"],
        "CE_linear_full": data["CE"],

        "CE_PCA_linear": compressed,

        "CE_quadratic128":
            quadratic_features(compressed),

        "learned_history":
            factorized_features(data, heads),

        "explicit_history":
            data["history"]
    }


def feature_budget(model):

    if model.endswith("_full"):
        return "full"

    return "128"


# ==========================================
# 6. CAUSAL ADAPTIVE EVALUATION
# ==========================================

def evaluate(
    seed, condition, model,
    policy, base_learner,
    X, targets, oracle, budget
):

    learner = copy.deepcopy(base_learner)
    learner.policy = policy

    count = len(targets)

    predicted = np.empty(
        count, dtype=np.int8
    )

    resets = np.zeros(
        count, dtype=np.int8
    )

    losses = np.empty(count)

    for i, (x, target) in enumerate(
        zip(X, targets)
    ):

        if i % 32 == 0:
            budget.check()

        pred, scores = learner.predict(x)

        predicted[i] = pred

        error = (
            np.eye(4)[target] - scores
        )

        losses[i] = np.mean(error ** 2)

        # Prediction is recorded before
        # learning from the actual outcome.

        resets[i] = learner.learn(
            x, target, scores
        )

    change = count // 2
    tail = min(50, change)

    correct = predicted == targets

    row = {
        "seed": seed,
        "condition": condition,
        "model": model,
        "policy": policy,

        "features": X.shape[1] - 1,

        "stable_accuracy": float(
            correct[:change].mean()
        ),

        "changed_accuracy": float(
            correct[change:].mean()
        ),

        "late_recovery": float(
            correct[-tail:].mean()
        ),

        "stable_rule_accuracy": float(
            np.mean(
                predicted[:change]
                == oracle[:change]
            )
        ),

        "late_rule_accuracy": float(
            np.mean(
                predicted[-tail:]
                == oracle[-tail:]
            )
        ),

        "oracle_stable": float(
            np.mean(
                oracle[:change]
                == targets[:change]
            )
        ),

        "oracle_late": float(
            np.mean(
                oracle[-tail:]
                == targets[-tail:]
            )
        ),

        "mean_error": float(losses.mean()),

        "stable_resets": int(
            resets[:change].sum()
        ),

        "changed_resets": int(
            resets[change:].sum()
        )
    }

    return row, predicted, resets, losses


# ==========================================
# 7. ONE INDEPENDENT SEED
# ==========================================

def run_seed(seed, config, budget):

    started = time.perf_counter()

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

    train_ids, _ = p3.make_world(
        seed + 71000,
        config["train"],
        changing=False
    )

    test_ids, oracle = p3.make_world(
        seed + 72000,
        config["test"],
        changing=True
    )

    cache = {}

    def get(ids, noise, clean, rng_seed):

        return collect(
            W, seed, patterns,
            encoder, memory,
            ids, noise,
            np.random.default_rng(rng_seed),
            budget, cache,
            clean_reference=clean
        )

    train = get(
        train_ids, 0.0, True,
        seed + 73000
    )

    tests = {
        "clean": get(
            test_ids, 0.0, True,
            seed + 74000
        ),

        "noisy": get(
            test_ids, NOISE, False,
            seed + 74000
        )
    }

    # The first half trains diagnostic
    # history heads and PCA.

    # The second half trains prediction
    # weights for ALL compared models.

    split = config["train"] // 2

    heads = fit_probes(
        train, split, seed
    )

    pca_c = PCA(
        train["C"][:split],
        PCA_COMPONENTS
    )

    pca_e = PCA(
        train["E"][:split],
        PCA_COMPONENTS
    )

    train_features = make_feature_sets(
        train, pca_c, pca_e, heads
    )

    test_features = {
        condition: make_feature_sets(
            data, pca_c, pca_e, heads
        )

        for condition, data in tests.items()
    }

    y_train = train_ids[3:][split:]
    y_test = test_ids[3:]

    rows = []
    probes = []
    perception_rows = []

    traces = {
        "targets": y_test,
        "oracle": oracle,
        "test_ids": test_ids
    }

    for condition, data in tests.items():

        probes.extend(
            probe_results(
                seed, condition, heads, data
            )
        )

        perception_rows.append({
            "seed": seed,
            "condition": condition,

            "exact":
                data["perception_exact"],

            "bit_accuracy":
                data["perception_bits"],

            "both_relevant_events_exact":
                data["both_relevant_events_exact"],

            "contextual_exact":
                data["contextual_exact"]
        })

    for model, features in train_features.items():

        budget.check()

        X = features[split:]

        fusion = p1.Fusion(
            X,
            feature_budget(model),
            seed + 40000
        )

        Z = fusion.transform(X)

        # Calculate initial weights and
        # inverse covariance only once.

        base = p2.OnlinePredictor(
            Z, y_train, "frozen"
        )

        for condition, data in (
            test_features.items()
        ):

            T = fusion.transform(data[model])

            # Full CER is a compression
            # diagnostic. Avoid expensive
            # adaptive sweeps on 384 features.

            policies = (
                ["frozen"]
                if model == "CER_linear_full"
                else POLICIES
            )

            for policy in policies:

                row, pred, resets, losses = (
                    evaluate(
                        seed, condition, model,
                        policy, base,
                        T, y_test, oracle, budget
                    )
                )

                rows.append(row)

                key = (
                    condition + "__"
                    + model + "__"
                    + policy
                )

                traces[key + "__prediction"] = pred
                traces[key + "__resets"] = resets
                traces[key + "__loss"] = losses

                if policy in (
                    "frozen", "rls_triggered"
                ):

                    print(
                        f"{condition:5s} | "
                        f"{model:19s} | "
                        f"{policy:14s} | "
                        f"Stable "
                        f"{row['stable_accuracy']:.1%} "
                        f"| Late "
                        f"{row['late_recovery']:.1%}",
                        flush=True
                    )

    np.testing.assert_array_equal(
        memory.W, initial_memory
    )

    timing = {
        "seed": seed,

        "seconds":
            time.perf_counter() - started,

        "unique_trajectories":
            len(cache),

        "cached_trajectories":
            int(train["cached"])
            + sum(
                int(data["cached"])
                for data in tests.values()
            )
    }

    return (
        rows, probes,
        perception_rows, timing, traces
    )


# ==========================================
# 8. DIAGNOSTIC SUMMARY
# ==========================================

def diagnose(rows, probes, perception, seeds):

    lookup = {
        (
            r["seed"], r["condition"],
            r["model"], r["policy"]
        ): r

        for r in rows
    }

    def score(
        condition, model,
        policy="frozen",
        metric="stable_accuracy"
    ):

        return np.array([
            lookup[
                (s, condition, model, policy)
            ][metric]

            for s in seeds
        ])

    def comparison(name, a, b):

        diff = a - b

        return {
            "test": name,
            "mean_gain_pp": float(
                100 * diff.mean()
            ),
            "positive_seeds": int(
                np.sum(diff > 0)
            ),
            "total_seeds": len(seeds),
            "differences_pp":
                (100 * diff).tolist()
        }

    tests = [

        comparison(
            "clean_input_vs_noisy",

            score("clean", "CER_linear128"),
            score("noisy", "CER_linear128")
        ),

        comparison(
            "remove_CER_compression",

            score("noisy", "CER_linear_full"),
            score("noisy", "CER_linear128")
        ),

        comparison(
            "remove_CE_compression",

            score("noisy", "CE_linear_full"),
            score("noisy", "CE_linear128")
        ),

        comparison(
            "quadratic_vs_PCA_linear",

            score("noisy", "CE_quadratic128"),
            score("noisy", "CE_PCA_linear")
        ),

        comparison(
            "quadratic_vs_standard_CE",

            score("noisy", "CE_quadratic128"),
            score("noisy", "CE_linear128")
        ),

        comparison(
            "learned_history_vs_standard_CE",

            score("noisy", "learned_history"),
            score("noisy", "CE_linear128")
        ),

        comparison(
            "RLS_vs_triggered_RLS",

            score(
                "noisy", "CE_linear128",
                "rls", "late_recovery"
            ),

            score(
                "noisy", "CE_linear128",
                "rls_triggered", "late_recovery"
            )
        )
    ]

    summary = {
        "completed_seeds": seeds,
        "comparisons": tests,

        "original_noisy_accuracy":
            float(
                score(
                    "noisy",
                    "CER_linear128"
                ).mean()
            ),

        "clean_original_accuracy":
            float(
                score(
                    "clean",
                    "CER_linear128"
                ).mean()
            ),

        "learned_history_accuracy":
            float(
                score(
                    "noisy",
                    "learned_history"
                ).mean()
            ),

        "learned_history_recovery":
            float(
                score(
                    "noisy",
                    "learned_history",
                    "rls_triggered",
                    "late_recovery"
                ).mean()
            )
    }

    return summary


# ==========================================
# 9. VALIDATION
# ==========================================

def self_test():

    p3.self_test()

    rng = np.random.default_rng(42)

    X = rng.normal(size=(100, 128))

    pca = PCA(X, 12)

    Z = pca.transform(X)

    assert Z.shape == (100, 12)

    np.testing.assert_allclose(
        pca.V.T @ pca.V,
        np.eye(12),
        atol=1e-10
    )

    # Check that the quadratic map can
    # expose a binary XOR relationship.

    inputs = np.tile(
        [[0, 0], [0, 1], [1, 0], [1, 1]],
        (50, 1)
    )

    labels = inputs[:, 0] ^ inputs[:, 1]

    features = quadratic_features(inputs)

    head = Head(
        features[:100],
        labels[:100],
        42
    )

    assert np.all(
        head.predict(features[100:])
        == labels[100:]
    )

    # Verify that modifying the final
    # unseen outcome cannot alter the
    # explicit history of that prediction.

    ids, _ = p3.make_world(
        42, 100, False
    )

    before = p3.history_features(ids)

    ids[-1] ^= 3

    after = p3.history_features(ids)

    np.testing.assert_array_equal(
        before, after
    )

    print(
        "PCA, quadratic integration and "
        "causal history validation passed.",
        flush=True
    )


# ==========================================
# 10. EXECUTION AND CHECKPOINTS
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

    timestamp = time.strftime(
        "%Y%m%d-%H%M%S"
    )

    results = (
        Path(__file__).parent
        / "results"
        / args.mode
        / timestamp
    )

    results.mkdir(
        parents=True, exist_ok=False
    )

    config.update({
        "experiment": "PREDICTION-0003B",
        "mode": args.mode,
        "noise": NOISE,
        "pca_components_per_branch":
            PCA_COMPONENTS,
        "training_split": 0.5,
        "policies": POLICIES
    })

    with open(
        results / "config.json", "w"
    ) as f:

        json.dump(config, f, indent=4)

    budget = p3.RuntimeBudget(
        config["seconds"]
    )

    self_test()

    rows = []
    probes = []
    perception = []
    timings = []

    completed = []
    stopped = False

    for seed in config["seeds"]:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        try:

            a, b, c, d, traces = run_seed(
                seed, config, budget
            )

        except p3.BudgetExceeded as error:

            print(str(error), flush=True)
            stopped = True
            break

        rows.extend(a)
        probes.extend(b)
        perception.extend(c)
        timings.append(d)
        completed.append(seed)

        p3.write_csv(
            results / "prediction.csv", rows
        )

        p3.write_csv(
            results / "probes.csv", probes
        )

        p3.write_csv(
            results / "perception.csv",
            perception
        )

        p3.write_csv(
            results / "timings.csv", timings
        )

        # Compact numerical event records
        # for independent result verification.

        np.savez_compressed(
            results / f"seed_{seed}.npz",
            **traces
        )

        print(
            f"Seed runtime: "
            f"{d['seconds']:.2f}s | "
            f"Unique neural trajectories: "
            f"{d['unique_trajectories']}",
            flush=True
        )

    decision = {}

    if completed:

        decision = diagnose(
            rows, probes,
            perception, completed
        )

        prediction_summary = p3.summarize(
            rows,

            ["condition", "model", "policy"],

            [
                "stable_accuracy",
                "late_recovery",
                "stable_rule_accuracy",
                "late_rule_accuracy",
                "oracle_stable",
                "oracle_late",
                "stable_resets",
                "changed_resets",
                "mean_error"
            ]
        )

        probe_summary = p3.summarize(
            probes,

            ["condition", "branch", "target"],

            [
                "stable_accuracy",
                "all_accuracy"
            ]
        )

        p3.write_csv(
            results / "prediction_summary.csv",
            prediction_summary
        )

        p3.write_csv(
            results / "probe_summary.csv",
            probe_summary
        )

        print("\n=== REPRESENTATION PROBES ===")

        for row in probe_summary:

            print(
                f"{row['condition']:5s} | "
                f"{row['branch']:2s} | "
                f"{row['target']:7s} | "
                f"{row['stable_accuracy']:.2%}"
            )

    decision.update({
        "requested_seeds": config["seeds"],
        "completed_seeds": completed,
        "budget_stopped": stopped,
        "formal_evaluation_complete": (
            args.mode != "pilot"
            and completed == config["seeds"]
        ),
        "elapsed_seconds": budget.elapsed()
    })

    with open(
        results / "decision.json", "w"
    ) as f:

        json.dump(decision, f, indent=4)

    print("\n=== DIAGNOSTIC RESULTS ===")

    print(json.dumps(decision, indent=4))

    print(
        f"\nTotal runtime: "
        f"{budget.elapsed():.2f}s"
    )

    print(f"Results: {results}")


if __name__ == "__main__":

    main()
