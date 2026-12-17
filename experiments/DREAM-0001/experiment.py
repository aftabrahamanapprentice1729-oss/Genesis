
"""
PROJECT GENESIS
DREAM-0001 — REVERIE

Offline neural dynamics and associative attractors.

Primary architecture: AEON (ADAM_TRINITY)
Reference: TRINITY computational backbone

No rewiring.
No learning during disconnected evaluation.
No environmental interaction during disconnection.
"""

from pathlib import Path
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime
import importlib.util
import argparse
import csv
import json
import sys
import time

import numpy as np


# =====================================================
# 1. EXISTING GENESIS IMPLEMENTATIONS
# =====================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

path = (
    ROOT / "experiments"
    / "EDEN-0006B" / "experiment.py"
)

spec = importlib.util.spec_from_file_location(
    "reverie_homeostasis", path
)

homeo = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = homeo

spec.loader.exec_module(homeo)

e6 = homeo.e6
p1 = homeo.p1
p3 = homeo.p3

N = 64

PRESETS = {
    "pilot": {
        "seeds": [46],
        "windows": 80,
        "random_trials": 16,
        "recall_steps": 32,
        "seconds": 45
    },

    "standard": {
        "seeds": [42, 43, 44, 45, 46],
        "windows": 120,
        "random_trials": 32,
        "recall_steps": 48,
        "seconds": 180
    }
}

AMPLITUDE_FLOOR = 0.01
MATCH_THRESHOLD = 0.90
IMPROVEMENT_THRESHOLD = 0.125


# =====================================================
# 2. MATHEMATICAL UTILITIES
# =====================================================

def bipolar(x):

    return np.where(
        np.asarray(x) >= 0,
        1, -1
    ).astype(np.int8)


def agreement(a, b):

    return float(
        np.mean(
            np.asarray(a) == np.asarray(b)
        )
    )


def best_match(a, memories):

    if len(memories) == 0:
        return -1, 0.0

    scores = np.mean(
        memories == a[None, :],
        axis=1
    )

    index = int(np.argmax(scores))

    return index, float(scores[index])


def norm(x):

    return float(
        np.linalg.norm(x)
    )


def ratio(x, reference):

    return norm(x) / max(
        norm(reference), 1e-12
    )


def unique_patterns(patterns):

    if not patterns:

        return np.empty(
            (0, N), dtype=np.int8
        )

    P = np.asarray(
        patterns, dtype=np.int8
    )

    assert P.ndim == 2
    assert P.shape[1] == N

    assert np.all(
        (P == 1) | (P == -1)
    )

    return np.unique(P, axis=0)


# =====================================================
# 3. RECORD ACTUAL CONSOLIDATED MEMORIES
# =====================================================

@contextmanager
def record_consolidations():

    cls = p1.AssociativeMemory

    original = cls.storkey

    captured = []

    def recording_storkey(
        self, pattern, *args, **kwargs
    ):

        P = np.asarray(pattern).copy()

        result = original(
            self, pattern,
            *args, **kwargs
        )

        captured.append(P)

        return result

    # Instrumentation only. The original
    # learning rule executes unchanged.

    cls.storkey = recording_storkey

    try:

        yield captured

    finally:

        cls.storkey = original


# =====================================================
# 4. REPRODUCE AEON
# =====================================================

def prepare_aeon(seed, budget):

    world_seed = 47000

    calibration = homeo.calibrate(
        seed, budget
    )

    W, code, encoder, feature_map = (
        calibration
    )

    with record_consolidations() as captured:

        adam = homeo.ResidualADAM(
            seed,
            world_seed,
            "ADAM_TRINITY",
            calibration
        )

        development = adam.advance(
            homeo.JUVENILE,
            True,
            budget
        )

    assert (
        development["age"]
        == homeo.JUVENILE
    )

    assert adam.neural

    memories = unique_patterns(
        captured
    )

    print(
        f"AEON: {len(memories)} "
        "unique consolidated patterns",
        flush=True
    )

    return {
        "W": W,
        "brain": adam.brain,
        "encoder": encoder,
        "memory": adam.memory,
        "patterns": memories,
        "organism": adam
    }


# =====================================================
# 5. TRINITY REFERENCE
# =====================================================

def prepare_trinity(seed, budget):

    W, _ = e6.ch.c2.build_reference(
        seed
    )

    patterns = np.asarray(
        p1.make_patterns(seed)
    )

    assert patterns.shape == (4, N)

    with record_consolidations() as captured:

        encoder, memory, familiar = (
            p1.prepare_memory(
                W, seed, patterns
            )
        )

    memories = unique_patterns(
        captured
    )

    brain = e6.NeuralBackbone(
        W, seed
    )

    # Give the reference backbone a
    # controlled waking sensory history.

    for _ in range(3):

        for pattern in patterns:

            brain.observe(pattern)

    budget.check()

    print(
        f"TRINITY: {len(memories)} "
        "unique consolidated patterns",
        flush=True
    )

    return {
        "W": W,
        "brain": brain,
        "encoder": encoder,
        "memory": memory,
        "patterns": memories,
        "organism": None
    }


# =====================================================
# 6. TRUE SENSORY DISCONNECTION
# =====================================================

def disconnected_step(brain):

    # Advance the existing neural dynamics
    # without external sensory stimulation.

    brain.chronos.observe(None)
    brain.equinox.observe(None)
    brain.rate.observe(None)

    # Read actual internal states directly.
    # Do not depend on optional wrapper keys.

    C, E, R = raw_states(brain)

    assert C.shape == (128,)
    assert E.shape == (128,)
    assert R.shape == (64,)

    for state in (C, E, R):

        assert np.all(np.isfinite(state))

    return C, E, R


def raw_states(brain):

    # Capture actual current state without
    # advancing the network.

    C = np.asarray(
        brain.chronos.x
    ).reshape(-1).copy()

    E = np.asarray(
        brain.equinox.brain.z
    ).reshape(-1)

    if np.iscomplexobj(E):

        E = np.concatenate(
            (E.real, E.imag)
        )

    else:

        E = E.reshape(-1)

    R = np.asarray(
        brain.rate.brain.r
    ).reshape(-1).copy()

    assert C.shape == (128,)
    assert E.shape == (128,)
    assert R.shape == (64,)

    return C, E.copy(), R


# =====================================================
# 7. PASSIVE REACTIVATION TEST
# =====================================================

def passive_test(
    seed, system, data,
    windows, budget
):

    brain = deepcopy(
        data["brain"]
    )

    resting = e6.NeuralBackbone(
        data["W"], seed
    )

    encoder = data["encoder"]

    memories = data["patterns"]

    waking = raw_states(brain)

    waking_code = bipolar(
        encoder.encode(waking[2])
    ).reshape(N)

    last_id, last_score = best_match(
        waking_code, memories
    )

    rows = []

    for window in range(1, windows+1):

        if window % 10 == 0:

            budget.check()

        C, E, R = disconnected_step(
            brain
        )

        C0, E0, R0 = disconnected_step(
            resting
        )

        code = bipolar(
            encoder.encode(R)
        ).reshape(N)

        resting_code = bipolar(
            encoder.encode(R0)
        ).reshape(N)

        memory_id, similarity = (
            best_match(code, memories)
        )

        _, resting_similarity = (
            best_match(
                resting_code,
                memories
            )
        )

        relative_rate = ratio(
            R, waking[2]
        )

        # Screening criterion only.
        # This is not proof of spontaneity.

        candidate = (
            memory_id >= 0
            and memory_id != last_id
            and window >= 5
            and relative_rate
                >= AMPLITUDE_FLOOR
            and similarity
                >= MATCH_THRESHOLD
            and similarity
                >= resting_similarity + 0.10
        )

        rows.append({
            "seed": seed,
            "system": system,
            "window": window,

            "chronos_norm": norm(C),
            "equinox_norm": norm(E),
            "rate_norm": norm(R),

            "chronos_relative":
                ratio(C, waking[0]),

            "equinox_relative":
                ratio(E, waking[1]),

            "rate_relative":
                relative_rate,

            "chronos_rest_difference":
                norm(C-C0),

            "equinox_rest_difference":
                norm(E-E0),

            "rate_rest_difference":
                norm(R-R0),

            "memory_id": memory_id,

            "memory_similarity":
                similarity,

            "resting_similarity":
                resting_similarity,

            "waking_memory_id":
                last_id,

            "waking_similarity":
                last_score,

            "candidate_reactivation":
                int(candidate)
        })

    # Require persistent candidate
    # identity, not a single threshold hit.

    longest = 0
    streak = 0
    previous = None

    for row in rows:

        if row["candidate_reactivation"]:

            current = row["memory_id"]

            streak = (
                streak+1
                if current == previous
                else 1
            )

            previous = current

            longest = max(
                longest, streak
            )

        else:

            streak = 0
            previous = None

    result = {
        "seed": seed,
        "system": system,

        "memories": len(memories),

        "final_chronos_relative":
            rows[-1]["chronos_relative"],

        "final_equinox_relative":
            rows[-1]["equinox_relative"],

        "final_rate_relative":
            rows[-1]["rate_relative"],

        "candidate_windows":
            sum(
                r["candidate_reactivation"]
                for r in rows
            ),

        "longest_candidate_streak":
            longest,

        "persistent_candidate":
            int(longest >= 3)
    }

    return rows, result


# =====================================================
# 8. CUE-FREE ASSOCIATIVE DYNAMICS
# =====================================================

def free_recall(M, initial, steps):

    state = np.asarray(
        initial, dtype=np.int8
    ).copy()

    history = [state.copy()]

    for _ in range(steps):

        field = M @ state

        # Zero field preserves the current
        # bit, rather than inventing +1.

        state = np.where(
            field > 1e-12,
            1,

            np.where(
                field < -1e-12,
                -1, state
            )
        ).astype(np.int8)

        history.append(
            state.copy()
        )

    H = np.asarray(history)

    stable = bool(
        np.all(H[-4:] == H[-1])
    )

    return state, stable


def associative_test(
    seed, system, data,
    trials, steps, budget
):

    memories = data["patterns"]

    if len(memories) == 0:

        return []

    M = np.asarray(
        data["memory"].W
    ).copy()

    assert M.shape == (N, N)

    assert np.all(
        np.isfinite(M)
    )

    assert np.allclose(
        np.diag(M), 0
    )

    rng = np.random.default_rng(
        seed + 91000
    )

    permutation = rng.permutation(N)

    matrices = {
        "learned": M,

        "permuted":
            M[np.ix_(
                permutation,
                permutation
            )],

        "zero":
            np.zeros_like(M)
    }

    initial_states = []

    # No known memory supplied as input.
    # The initial condition is random.

    for trial in range(trials):

        initial = rng.choice(
            [-1, 1], size=N
        ).astype(np.int8)

        initial_states.append((
            "random_start",
            trial,
            -1,
            initial
        ))

    # Positive control:
    # corrupt a known memory by 8 bits.

    for target, pattern in enumerate(memories):

        for repetition in range(3):

            initial = pattern.copy()

            flipped = rng.choice(
                N, size=8,
                replace=False
            )

            initial[flipped] *= -1

            initial_states.append((
                "corrupted_memory",
                repetition,
                target,
                initial
            ))

    rows = []

    for kind, trial, target, initial in (
        initial_states
    ):

        budget.check()

        if target >= 0:

            start_similarity = agreement(
                initial,
                memories[target]
            )

        else:

            _, start_similarity = best_match(
                initial, memories
            )

        for control, matrix in (
            matrices.items()
        ):

            final, stable = free_recall(
                matrix,
                initial,
                steps
            )

            identity, similarity = best_match(
                final, memories
            )

            if target >= 0:

                end_similarity = agreement(
                    final,
                    memories[target]
                )

            else:

                end_similarity = similarity

            improvement = (
                end_similarity
                - start_similarity
            )

            success = (
                stable
                and end_similarity
                    >= MATCH_THRESHOLD
                and improvement
                    >= IMPROVEMENT_THRESHOLD
            )

            rows.append({
                "seed": seed,
                "system": system,
                "condition": kind,
                "control": control,
                "trial": trial,
                "target": target,
                "final_identity": identity,

                "start_similarity":
                    start_similarity,

                "end_similarity":
                    end_similarity,

                "improvement":
                    improvement,

                "stable":
                    int(stable),

                "exact":
                    int(
                        stable
                        and end_similarity == 1.0
                    ),

                "successful_recovery":
                    int(success)
            })

    assert np.array_equal(
        M, data["memory"].W
    )

    return rows


# =====================================================
# 9. FROZEN-STATE VALIDATION
# =====================================================

def protected_state(data):

    arrays = {
        "memory":
            data["memory"].W.copy(),

        "encoder":
            data["encoder"].W.copy()
    }

    organism = data["organism"]

    if organism is not None:

        arrays.update({
            "base_weights":
                organism.W.copy(),

            "residual_weights":
                organism.V.copy(),

            "world_weights":
                organism.world_model.W.copy(),

            "world_covariance":
                organism.world_model.P.copy(),

            "environment_age":
                np.asarray(
                    organism.trial.world.age
                ),

            "environment_energy":
                np.asarray(
                    organism.trial.world.energy
                )
        })

    return arrays


def validate_frozen(before, data):

    after = protected_state(data)

    for key in before:

        if not np.array_equal(
            before[key], after[key]
        ):

            raise AssertionError(
                f"Protected state changed: {key}"
            )


def self_test():

    rng = np.random.default_rng(1)

    p = rng.choice(
        [-1, 1], size=N
    ).astype(np.int8)

    # Artificial positive control for
    # the diagnostic mathematical operator.

    M = np.outer(
        p, p
    ).astype(float) / N

    np.fill_diagonal(M, 0)

    initial = p.copy()

    initial[:8] *= -1

    final, stable = free_recall(
        M, initial, 16
    )

    assert stable
    assert np.array_equal(final, p)

    final, stable = free_recall(
        np.zeros((N, N)),
        initial,
        16
    )

    assert stable
    assert np.array_equal(
        final, initial
    )

    assert agreement(
        p, initial
    ) == 0.875

    print(
        "Mathematical controls passed."
    )


# =====================================================
# 10. RESULTS AND SUMMARY
# =====================================================

def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize_association(rows):

    groups = {}

    for row in rows:

        key = (
            row["system"],
            row["condition"],
            row["control"]
        )

        groups.setdefault(
            key, []
        ).append(row)

    summary = []

    for key, group in sorted(
        groups.items()
    ):

        system, condition, control = key

        # Equal weight per brain seed.
        # Do not overweight individuals
        # that consolidated more patterns.

        seed_groups = {}

        for row in group:

            seed_groups.setdefault(
                row["seed"], []
            ).append(row)

        def seed_mean(metric):

            values = [

                np.mean([
                    r[metric]
                    for r in seed_rows
                ])

                for seed_rows in
                    seed_groups.values()
            ]

            return float(
                np.mean(values)
            )

        summary.append({
            "system": system,
            "condition": condition,
            "control": control,

            "seeds": len(seed_groups),
            "trials": len(group),

            "mean_start":
                seed_mean(
                    "start_similarity"
                ),

            "mean_end":
                seed_mean(
                    "end_similarity"
                ),

            "mean_improvement":
                seed_mean(
                    "improvement"
                ),

            "stable_fraction":
                seed_mean("stable"),

            "exact_fraction":
                seed_mean("exact"),

            "success_fraction":
                seed_mean(
                    "successful_recovery"
                )
        })

    return summary


def save_results(
    output,
    passive_rows,
    passive_summary,
    association_rows,
    completed,
    config,
    elapsed
):

    association_summary = (
        summarize_association(
            association_rows
        )
    )

    write_csv(
        output / "passive_activity.csv",
        passive_rows
    )

    write_csv(
        output / "passive_summary.csv",
        passive_summary
    )

    write_csv(
        output / "associative_trials.csv",
        association_rows
    )

    write_csv(
        output / "associative_summary.csv",
        association_summary
    )

    decision = {
        "experiment":
            "DREAM-0001",

        "name":
            "REVERIE",

        "requested_seeds":
            config["seeds"],

        "completed_seeds":
            completed,

        "complete":
            completed == config["seeds"],

        "elapsed_seconds":
            elapsed,

        "persistent_candidates": [
            r for r in passive_summary
            if r["persistent_candidate"]
        ],

        "passive_summary":
            passive_summary,

        "associative_summary":
            association_summary,

        "interpretation": (
            "Passive dynamics and explicit "
            "cue-free associative iteration "
            "are separate experiments. "
            "Neither alone establishes "
            "spontaneous dreaming."
        )
    }

    (output / "decision.json").write_text(
        json.dumps(
            decision, indent=4
        ),
        encoding="utf-8"
    )


# =====================================================
# 11. MAIN EXPERIMENT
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
        type=float,
        default=None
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

    output = (
        HERE / "results"
        / datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (output / "config.json").write_text(
        json.dumps(
            config, indent=4
        ),
        encoding="utf-8"
    )

    start = time.perf_counter()

    budget = p3.RuntimeBudget(
        config["seconds"]
    )

    print(
        "\n=== DREAM-0001: REVERIE ==="
    )

    self_test()

    passive_rows = []
    passive_summary = []
    association_rows = []
    completed = []

    for seed in config["seeds"]:

        print(
            f"\n=== BRAIN SEED {seed} ===",
            flush=True
        )

        seed_passive = []
        seed_summary = []
        seed_association = []

        for system, prepare in (
            ("AEON", prepare_aeon),
            ("TRINITY", prepare_trinity)
        ):

            data = prepare(
                seed, budget
            )

            before = protected_state(
                data
            )

            rows, result = passive_test(
                seed,
                system,
                data,
                config["windows"],
                budget
            )

            association = associative_test(
                seed,
                system,
                data,
                config["random_trials"],
                config["recall_steps"],
                budget
            )

            validate_frozen(
                before, data
            )

            seed_passive.extend(rows)

            seed_summary.append(result)

            seed_association.extend(
                association
            )

            print(
                f"{system:9s} | "
                f"C={result['final_chronos_relative']:.6g} "
                f"E={result['final_equinox_relative']:.6g} "
                f"R={result['final_rate_relative']:.6g} "
                f"| Candidates="
                f"{result['candidate_windows']} "
                f"| Frozen validation passed",

                flush=True
            )

        # Checkpoint complete matched seeds.

        passive_rows.extend(
            seed_passive
        )

        passive_summary.extend(
            seed_summary
        )

        association_rows.extend(
            seed_association
        )

        completed.append(seed)

        save_results(
            output,
            passive_rows,
            passive_summary,
            association_rows,
            completed,
            config,
            time.perf_counter()-start
        )

    print(
        "\n=== ASSOCIATIVE RESULTS ==="
    )

    for row in summarize_association(
        association_rows
    ):

        print(
            f"{row['system']:9s} "
            f"{row['condition']:18s} "
            f"{row['control']:9s} | "

            f"Similarity "
            f"{row['mean_end']:.4f} | "

            f"Exact "
            f"{100*row['exact_fraction']:.2f}% | "

            f"Recovery "
            f"{100*row['success_fraction']:.2f}%"
        )

    print(
        "\n=== REVERIE COMPLETE ==="
    )

    print(
        "Elapsed:",
        round(
            time.perf_counter()-start,
            3
        ),
        "seconds"
    )

    print(
        "Results:", output
    )


if __name__ == "__main__":

    main()
