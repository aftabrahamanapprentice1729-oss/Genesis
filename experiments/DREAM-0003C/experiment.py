
"""
PROJECT GENESIS
DREAM-0003C — PHANTASIA: Reconstruction

Compare native and quadratic readouts.
Evaluate extended autoregressive generation.

Both architectures use persistent checkpoints.
No neural rewiring.
No core retraining.
No historical experiment imports.
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime

import argparse
import csv
import hashlib
import json
import sys
import time

import numpy as np


# =====================================================
# 1. PERMANENT ARCHITECTURES
# =====================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

from src.architectures import aeon, trinity
from src.checkpointing import load
from src.checkpointing.checkpoint import state_digest


PATHS = {
    "AEON": (
        ROOT / "checkpoints/aeon"
        / "juvenile_seed46_world47000.gcp"
    ),

    "TRINITY": (
        ROOT / "checkpoints/trinity"
        / "synapse_seed172_train1200.gcp"
    )
}

PRESETS = {
    "pilot": {
        "seeds": [202],
        "test_episodes": 6,
        "seconds": 45
    },

    "standard": {
        "seeds": list(range(202, 207)),
        "test_episodes": 24,
        "seconds": 240
    }
}

HEADS = {
    "NATIVE32": ("native", 32),
    "NATIVE_FULL": ("native", None),

    "QUADRATIC32": ("quadratic", 32),
    "QUADRATIC_FULL": ("quadratic", None)
}

HORIZONS = (1, 2, 4, 8, 16, 32)

PROMPT = 5
HORIZON = 32

TRAIN_EPISODES = 20
TRAIN_LENGTH = 32

RIDGE = 0.02


# =====================================================
# 2. TASK GENERATION
# =====================================================

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def rule(history):

    return (
        int(history[-1])
        + int(history[-3])
        + 1
    ) % 4


def make_data(seed, n_test):

    # Reproduce PHANTASIA's delayed-task
    # training and initial test prompts.

    rng = np.random.default_rng(
        seed * 1000 + 1
    )

    permutation = rng.permutation(4)

    train = []
    test = []

    for _ in range(TRAIN_EPISODES):

        history = rng.integers(
            0, 4, size=3
        ).tolist()

        while len(history) < TRAIN_LENGTH:

            target = rule(history)

            # Broaden training history coverage.

            if rng.random() < 0.15:

                target = int(
                    rng.integers(4)
                )

            history.append(target)

        train.append(history)

    for _ in range(n_test):

        history = rng.integers(
            0, 4, size=PROMPT
        ).tolist()

        for _ in range(HORIZON):

            history.append(
                rule(history)
            )

        test.append(history)

    return permutation, train, test


# =====================================================
# 3. FROZEN STATE VALIDATION
# =====================================================

def protected(obj, name):

    if name == "AEON":

        arrays = (
            obj.W,
            obj.V,
            obj.world_model.W,
            obj.world_model.P,
            obj.memory.W,
            obj.encoder.W
        )

        world = {
            k: v
            for k, v in vars(obj.world).items()
            if k != "rng"
        }

        extra = (
            deepcopy(world),

            deepcopy(
                obj.world.rng.bit_generator.state
            ),

            deepcopy(
                obj.trial.rng.bit_generator.state
            )
        )

    else:

        arrays = (
            obj.memory.W,
            obj.encoder.W,
            obj.learner.W,
            obj.learner.P
        )

        extra = ()

    return (
        tuple(a.copy() for a in arrays)
        + (obj.memory.writes,)
        + extra
    )


def check_frozen(before, obj, name):

    after = protected(obj, name)

    assert len(before) == len(after)

    for a, b in zip(before, after):

        if isinstance(a, np.ndarray):

            np.testing.assert_array_equal(
                a, b
            )

        else:

            assert a == b, (
                "Frozen state changed"
            )


# =====================================================
# 4. NATIVE ARCHITECTURE INTERFACES
# =====================================================

class Probe:

    def __init__(
        self, name, checkpoint, permutation
    ):

        self.name = name

        self.obj = deepcopy(checkpoint)

        self.permutation = permutation

    def observe(self, symbol):

        obj = self.obj

        if self.name == "TRINITY":

            # Preserve TRINITY's native
            # serial perceptual processing.

            pattern = obj.patterns[
                self.permutation[symbol]
            ]

            observations = np.repeat(
                pattern[None, :],
                5,
                axis=0
            )

            result = obj.observe(
                observations
            )

            C = result["C"]
            E = result["E"]

            pca_c = obj.pca_c
            pca_e = obj.pca_e

            # Remove existing bias because
            # the diagnostic head adds one.

            native = result["features"][:-1]

        else:

            # Preserve AEON's native
            # parallel sensory processing.

            obs = np.zeros(9)

            obs[
                self.permutation[symbol]
            ] = 1.0

            obs[8] = 1.0

            # Virtual observations only.
            # The actual environment is frozen.

            obj.trial.observation = obs.copy()

            obj.trial.x = (
                obj.trial.adam.features(
                    obs,
                    obj.world.energy
                )
            )

            obj.observe(False)

            C = obj.C
            E = obj.E

            pca_c = obj.feature_map.pca_c
            pca_e = obj.feature_map.pca_e

            native = np.concatenate((
                obj.trial.x,
                obj.z
            ))

        # Access each architecture's existing
        # PCA and quadratic representations.

        compressed = np.column_stack((
            pca_c.transform(C[None, :]),
            pca_e.transform(E[None, :])
        ))

        quadratic = (
            trinity.quadratic_features(
                compressed
            )[0]
        )

        expected_native = (
            100 if self.name == "AEON"
            else 128
        )

        expected_quadratic = (
            152 if self.name == "AEON"
            else 324
        )

        assert native.shape == (
            expected_native,
        )

        assert quadratic.shape == (
            expected_quadratic,
        )

        assert np.isfinite(native).all()
        assert np.isfinite(quadratic).all()

        return {
            "native": native.copy(),

            "quadratic": quadratic.copy()
        }


# =====================================================
# 5. EXPERIMENTAL READOUT
# =====================================================

class Head:

    def __init__(self, X, y, width):

        self.mean = X.mean(axis=0)

        std = X.std(axis=0)

        self.std = np.where(
            std > 1e-6,
            std,
            1.0
        )

        Z = np.clip(
            (X - self.mean) / self.std,
            -8.0,
            8.0
        )

        self.width = width

        self.projection = None

        # Only the 32D variants use
        # additional PCA compression.

        if width is not None:

            _, _, V = np.linalg.svd(
                Z,
                full_matrices=False
            )

            self.projection = V[:width].T

        F = self.transform(X)

        penalty = (
            RIDGE * np.eye(F.shape[1])
        )

        # Do not regularize bias.

        penalty[-1, -1] = 0.0

        Y = np.eye(4)[y]

        self.W = np.linalg.solve(
            F.T @ F / len(F) + penalty,
            F.T @ Y / len(F)
        )

        assert np.isfinite(
            self.W
        ).all()

    def transform(self, X):

        Z = np.clip(
            (
                np.atleast_2d(X)
                - self.mean
            ) / self.std,

            -8.0,
            8.0
        )

        if self.projection is not None:

            Z = Z @ self.projection

            Z = np.pad(
                Z,
                (
                    (0, 0),

                    (
                        0,
                        self.width - Z.shape[1]
                    )
                )
            )

        return np.column_stack((
            Z,
            np.ones(len(Z))
        ))

    def predict(self, x):

        features = self.transform(x)[0]

        return int(
            np.argmax(
                features @ self.W
            )
        )


# =====================================================
# 6. TRAIN ALL READOUTS
# =====================================================

def fit_heads(
    name,
    checkpoint,
    permutation,
    train,
    budget
):

    X = {
        "native": [],
        "quadratic": []
    }

    y = []

    before = protected(
        checkpoint, name
    )

    for sequence in train:

        budget.check()

        probe = Probe(
            name,
            checkpoint,
            permutation
        )

        for t, symbol in enumerate(
            sequence[:-1]
        ):

            features = probe.observe(
                symbol
            )

            if t >= 2:

                for key in X:

                    X[key].append(
                        features[key]
                    )

                y.append(
                    sequence[t+1]
                )

        check_frozen(
            before,
            probe.obj,
            name
        )

    X = {
        k: np.stack(v)
        for k, v in X.items()
    }

    y = np.asarray(
        y, dtype=int
    )

    heads = {}

    for head, (stage, width) in (
        HEADS.items()
    ):

        heads[head] = Head(
            X[stage],
            y,
            width
        )

    return heads


# =====================================================
# 7. AUTOREGRESSIVE GENERATION
# =====================================================

def neural_episode(
    name,
    checkpoint,
    permutation,
    sequence,
    heads,
    budget
):

    before = protected(
        checkpoint, name
    )

    probe = Probe(
        name,
        checkpoint,
        permutation
    )

    for symbol in sequence[:PROMPT]:

        x = probe.observe(symbol)

    # Teacher and imagination branches
    # initially share an identical state.
    #
    # Once their inputs differ, each branch
    # receives an independent neural state.

    groups = [
        (
            probe,
            x,
            ["teacher", *HEADS]
        )
    ]

    histories = {
        head: list(sequence[:PROMPT])
        for head in HEADS
    }

    rows = []

    for k in range(HORIZON):

        budget.check()

        actual = sequence[PROMPT+k]

        teacher = {}
        imagined = {}

        next_groups = []

        for probe, x, members in groups:

            routes = {}

            for head in members:

                if head == "teacher":

                    teacher = {

                        h: heads[h].predict(
                            x[HEADS[h][0]]
                        )

                        for h in HEADS
                    }

                    # Teacher-forced branch.

                    stimulus = actual

                else:

                    # Imagination branch.
                    # No ground-truth input.

                    stimulus = heads[
                        head
                    ].predict(
                        x[HEADS[head][0]]
                    )

                    imagined[head] = (
                        stimulus
                    )

                routes.setdefault(
                    stimulus, []
                ).append(head)

            if k+1 < HORIZON:

                # Duplicate the state before
                # advancing any different path.

                branches = (
                    [probe]

                    + [
                        deepcopy(probe)

                        for _ in range(
                            len(routes)-1
                        )
                    ]
                )

                for branch, route in zip(
                    branches,
                    routes.items()
                ):

                    stimulus, members = route

                    features = (
                        branch.observe(
                            stimulus
                        )
                    )

                    next_groups.append((
                        branch,
                        features,
                        members
                    ))

            else:

                check_frozen(
                    before,
                    probe.obj,
                    name
                )

        for head in HEADS:

            ip = imagined[head]
            tp = teacher[head]

            coherent = int(
                ip == rule(
                    histories[head]
                )
            )

            rows.append({
                "system": name,
                "readout": head,

                "step": k+1,

                "actual": actual,
                "teacher": tp,
                "imagined": ip,

                "teacher_correct":
                    int(tp == actual),

                "correct":
                    int(ip == actual),

                "coherent":
                    coherent,

                "parameters":
                    heads[head].W.size
            })

            histories[head].append(ip)

        groups = next_groups

    return rows


# =====================================================
# 8. BASELINE CONTROLS
# =====================================================

def control_tables(train):

    markov = np.zeros(
        (4, 4), dtype=int
    )

    history = np.zeros(
        (4, 4, 4, 4),
        dtype=int
    )

    for seq in train:

        for t in range(
            2, len(seq)-1
        ):

            a, b, c = seq[t-2:t+1]

            target = seq[t+1]

            markov[c, target] += 1

            history[
                a, b, c, target
            ] += 1

    return markov, history


def control_episode(
    sequence, name, markov, history
):

    def predict(h):

        if name == "ORACLE":

            return rule(h)

        if name == "MARKOV":

            return int(
                markov[h[-1]].argmax()
            )

        counts = history[
            tuple(h[-3:])
        ]

        if counts.sum():

            return int(counts.argmax())

        return int(
            markov[h[-1]].argmax()
        )

    th = list(sequence[:PROMPT])

    ih = th.copy()

    rows = []

    for k, actual in enumerate(
        sequence[PROMPT:]
    ):

        tp = predict(th)

        ip = predict(ih)

        rows.append({
            "system": name,
            "readout": "CONTROL",

            "step": k+1,

            "actual": actual,
            "teacher": tp,
            "imagined": ip,

            "teacher_correct":
                int(tp == actual),

            "correct":
                int(ip == actual),

            "coherent":
                int(ip == rule(ih)),

            # No neural readout parameters.
            # Table entries are not counted here.

            "parameters": 0
        })

        th.append(actual)
        ih.append(ip)

    return rows


# =====================================================
# 9. RESULT PROCESSING
# =====================================================

METRICS = (
    "teacher_accuracy",
    "rollout_accuracy",
    "endpoint_accuracy",
    "coherence",
    "full_sequence"
)


def write_csv(path, rows):

    if not rows:
        return

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def summarize(rows):

    grouped = {}

    for row in rows:

        key = (
            row["seed"],
            row["system"],
            row["readout"]
        )

        grouped.setdefault(
            key, []
        ).append(row)

    output = []

    for key, group in sorted(
        grouped.items()
    ):

        seed, system, head = key

        for horizon in HORIZONS:

            records = [

                r for r in group

                if r["step"] <= horizon
            ]

            endings = [

                r for r in records

                if r["step"] == horizon
            ]

            assert len(records) == (
                horizon * len(endings)
            )

            failed = {

                r["episode"]

                for r in records

                if not r["correct"]
            }

            output.append({
                "seed": seed,

                "system": system,

                "readout": head,

                "horizon": horizon,

                "episodes": len(endings),

                "parameters":
                    group[0]["parameters"],

                "teacher_accuracy":
                    float(np.mean([

                        r["teacher_correct"]

                        for r in records
                    ])),

                "rollout_accuracy":
                    float(np.mean([

                        r["correct"]

                        for r in records
                    ])),

                "endpoint_accuracy":
                    float(np.mean([

                        r["correct"]

                        for r in endings
                    ])),

                "coherence":
                    float(np.mean([

                        r["coherent"]

                        for r in records
                    ])),

                "full_sequence":
                    1.0 - (
                        len(failed)
                        / len(endings)
                    )
            })

    return output


# =====================================================
# 10. PAIRED ANALYSIS AND CHECKPOINT RESULTS
# =====================================================

def finish(
    output,
    rows,
    completed,
    seeds,
    hashes,
    config,
    start
):

    seed_summary = summarize(rows)

    groups = {}

    for row in seed_summary:

        key = (
            row["system"],
            row["readout"],
            row["horizon"]
        )

        groups.setdefault(
            key, []
        ).append(row)

    summary = []

    for key, group in sorted(
        groups.items()
    ):

        system, head, horizon = key

        result = {
            "system": system,

            "readout": head,

            "horizon": horizon,

            "seeds": len(group),

            "parameters":
                group[0]["parameters"]
        }

        for metric in METRICS:

            result[metric] = float(
                np.mean([

                    r[metric]

                    for r in group
                ])
            )

        summary.append(result)

    lookup = {

        (
            r["seed"],
            r["system"],
            r["readout"],
            r["horizon"]
        ): r

        for r in seed_summary
    }

    paired = []

    for system in PATHS:

        for head in HEADS:

            if (
                head == "NATIVE32"
                or not completed
            ):

                continue

            for horizon in HORIZONS:

                differences = []

                for seed in completed:

                    candidate = lookup[
                        seed,
                        system,
                        head,
                        horizon
                    ]

                    baseline = lookup[
                        seed,
                        system,
                        "NATIVE32",
                        horizon
                    ]

                    differences.append(

                        candidate[
                            "rollout_accuracy"
                        ]

                        - baseline[
                            "rollout_accuracy"
                        ]
                    )

                d = np.asarray(
                    differences
                )

                paired.append({
                    "system": system,

                    "readout": head,

                    "horizon": horizon,

                    "mean_gain":
                        float(d.mean()),

                    "wins":
                        int(np.sum(
                            d > 1e-12
                        )),

                    "ties":
                        int(np.sum(
                            abs(d) <= 1e-12
                        )),

                    "losses":
                        int(np.sum(
                            d < -1e-12
                        ))
                })

    unchanged = all(

        sha(PATHS[k]) == v

        for k, v in hashes.items()
    )

    assert unchanged

    write_csv(
        output / "rollouts.csv",
        rows
    )

    write_csv(
        output / "seed_summary.csv",
        seed_summary
    )

    write_csv(
        output / "summary.csv",
        summary
    )

    write_csv(
        output / "paired.csv",
        paired
    )

    decision = {
        "experiment": "DREAM-0003C",

        "name": "RECONSTRUCTION",

        "config": config,

        "requested": seeds,

        "completed": completed,

        "complete":
            completed == seeds,

        "elapsed_seconds":
            time.perf_counter()-start,

        "checkpoints_unchanged":
            unchanged,

        "checkpoint_hashes":
            hashes,

        "summary":
            summary,

        "paired":
            paired
    }

    temporary = output / "decision.tmp"

    temporary.write_text(
        json.dumps(
            decision, indent=2
        )
    )

    temporary.replace(
        output / "decision.json"
    )


# =====================================================
# 11. EXECUTION
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=PRESETS,
        default="pilot"
    )

    parser.add_argument(
        "--max-seconds",
        type=float
    )

    args = parser.parse_args()

    config = deepcopy(
        PRESETS[args.mode]
    )

    config["mode"] = args.mode

    if args.max_seconds is not None:

        config["seconds"] = (
            args.max_seconds
        )

    seeds = config["seeds"]

    start = time.perf_counter()

    budget = trinity.RuntimeBudget(
        config["seconds"]
    )

    output = (
        HERE / "results"

        / datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    (output / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    hashes = {

        k: sha(v)

        for k, v in PATHS.items()
    }

    # Load only our own trusted checkpoints.

    brains = {

        k: load(v, trusted=True)

        for k, v in PATHS.items()
    }

    assert isinstance(
        brains["AEON"],
        aeon.AEON
    )

    assert isinstance(
        brains["TRINITY"],
        trinity.Trinity
    )

    parent = {

        k: state_digest(v)

        for k, v in brains.items()
    }

    rows = []

    completed = []

    print(
        "\n=== DREAM-0003C: RECONSTRUCTION ==="
    )

    print(
        "Persistent checkpoints loaded."
    )

    finish(
        output,
        rows,
        completed,
        seeds,
        hashes,
        config,
        start
    )

    for seed in seeds:

        print(
            f"\n=== TASK SEED {seed} ===",
            flush=True
        )

        block = []

        try:

            permutation, train, test = (
                make_data(
                    seed,
                    config["test_episodes"]
                )
            )

            markov, history = (
                control_tables(train)
            )

            for name, brain in (
                brains.items()
            ):

                heads = fit_heads(
                    name,
                    brain,
                    permutation,
                    train,
                    budget
                )

                print(
                    name,
                    "readouts trained.",
                    flush=True
                )

                for i, sequence in enumerate(
                    test
                ):

                    result = neural_episode(
                        name,
                        brain,
                        permutation,
                        sequence,
                        heads,
                        budget
                    )

                    for row in result:

                        block.append({
                            "seed": seed,

                            "episode": i,

                            **row
                        })

            for name in (
                "MARKOV",
                "HISTORY",
                "ORACLE"
            ):

                for i, sequence in enumerate(
                    test
                ):

                    result = control_episode(
                        sequence,
                        name,
                        markov,
                        history
                    )

                    for row in result:

                        block.append({
                            "seed": seed,

                            "episode": i,

                            **row
                        })

            assert all(

                r["correct"] == 1

                for r in block

                if r["system"] == "ORACLE"
            )

            expected = (

                11

                * config["test_episodes"]

                * HORIZON
            )

            assert len(block) == expected

            identifiers = {

                (
                    r["seed"],
                    r["system"],
                    r["readout"],
                    r["episode"],
                    r["step"]
                )

                for r in block
            }

            assert len(identifiers) == expected

            assert all(

                state_digest(brains[k]) == v

                for k, v in parent.items()
            )

        except trinity.p3.BudgetExceeded:

            print(
                "Runtime budget reached. "
                "Incomplete seed discarded.",
                flush=True
            )

            break

        rows.extend(block)

        completed.append(seed)

        for result in summarize(block):

            if result["horizon"] not in (
                8, 32
            ):

                continue

            print(
                f"{result['system']:8s} "

                f"{result['readout']:15s} "

                f"H={result['horizon']:2d} | "

                f"One-step "
                f"{result['teacher_accuracy']:.2%} | "

                f"Rollout "
                f"{result['rollout_accuracy']:.2%} | "

                f"Coherence "
                f"{result['coherence']:.2%}",

                flush=True
            )

        finish(
            output,
            rows,
            completed,
            seeds,
            hashes,
            config,
            start
        )

    finish(
        output,
        rows,
        completed,
        seeds,
        hashes,
        config,
        start
    )

    print(
        "\n=== RECONSTRUCTION FINISHED ==="
    )

    print(
        "Completed seeds:",
        completed
    )

    print(
        "Elapsed:",
        round(
            time.perf_counter()-start,
            2
        ),
        "seconds"
    )

    print(
        "Results:", output
    )


if __name__ == "__main__":

    main()
