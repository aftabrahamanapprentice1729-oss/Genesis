
"""
PROJECT GENESIS
DREAM-0002 — ECHO

Feature-level offline experience replay.

Primary architecture: AEON
Legacy model identifier: ADAM_TRINITY

No neural rewiring.
No fabricated rewards.
Matched offline learning budgets.
"""

from pathlib import Path
from datetime import datetime
from copy import deepcopy
from contextlib import contextmanager

import argparse
import importlib.util
import csv
import json
import time
import sys

import numpy as np


# =====================================================
# 1. EXISTING GENESIS COMPONENTS
# =====================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "echo_homeostasis",
    ROOT / "experiments"
    / "EDEN-0006B" / "experiment.py"
)

homeo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = homeo
spec.loader.exec_module(homeo)

p3 = homeo.p3

N = 64
BASE_DIM = 36
NEURAL_DIM = 64
MODEL_DIM = 101

ALPHA = homeo.original.ALPHA
GAMMA = homeo.original.GAMMA

INFLUENCE = 0.5

CONDITIONS = (
    "NO_REPLAY",
    "ORDERED",
    "SHUFFLED",
    "UNIFORM",
    "ASSOCIATIVE",
    "EXTRA_REAL"
)

PRESETS = {
    "pilot": {
        "seeds": [46],
        "replay_updates": 64,
        "seconds": 45
    },

    "standard": {
        "seeds": [42, 43, 44, 45, 46],
        "replay_updates": 128,
        "seconds": 180
    }
}


# =====================================================
# 2. BASIC UTILITIES
# =====================================================

def finite(*arrays):

    for x in arrays:

        if not np.all(np.isfinite(x)):

            raise FloatingPointError(
                "Nonfinite numerical state"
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


@contextmanager
def override_method(obj, name, replacement):

    existed = name in vars(obj)

    previous = vars(obj).get(name)

    setattr(obj, name, replacement)

    try:

        yield

    finally:

        if existed:

            setattr(
                obj, name, previous
            )

        else:

            delattr(obj, name)


# =====================================================
# 3. READ CURRENT AEON STATE
# =====================================================

def model_input(adam):

    m = np.asarray(
        adam.model_input(),
        dtype=float
    ).copy()

    assert m.shape == (MODEL_DIM,)

    assert m[-1] == 1.0

    assert np.allclose(
        m[:BASE_DIM],
        adam.trial.x
    )

    assert np.allclose(
        m[BASE_DIM:-1],
        adam.z
    )

    finite(m)

    return m


def parameter_state(adam):

    return {
        "base": adam.W.copy(),
        "residual": adam.V.copy(),
        "prediction":
            adam.world_model.W.copy(),
        "covariance":
            adam.world_model.P.copy(),
        "memory":
            adam.memory.W.copy()
    }


def assert_same_state(before, after):

    assert before.keys() == after.keys()

    for key in before:

        if not np.array_equal(
            before[key],
            after[key]
        ):

            raise AssertionError(
                f"Unexpected change: {key}"
            )


# =====================================================
# 4. RECORD REAL EXPERIENCE
# =====================================================

def record_life(
    adam,
    steps,
    learning,
    budget
):

    """
    Instrument the existing world transition.

    Actual AEON learning and environmental
    interaction remain unchanged.
    """

    world = adam.trial.world

    original_transition = world.transition
    original_update = adam.world_model.update

    records = []

    update_count = 0

    before = parameter_state(adam)

    def transition(action):

        m = model_input(adam)

        tr = original_transition(action)

        reward = float(
            homeo.original.old.calculate_reward(
                "clipped", tr
            )
        )

        observation = np.asarray(
            tr["observation"],
            dtype=float
        ).reshape(-1)

        assert observation.shape == (9,)

        target = np.concatenate((
            observation,
            [reward]
        ))

        finite(target)

        records.append({
            "m": m,
            "action": int(action),
            "reward": reward,
            "target": target,

            "terminal":
                not bool(tr["alive"]),

            "energy":
                float(world.energy),

            "ate":
                int(bool(tr["ate"]))
        })

        return tr

    def update(x, action, target):

        nonlocal update_count

        # Validate that the archived transition
        # matches the actual original model update.

        assert records

        recorded = records[-1]

        np.testing.assert_allclose(
            x,
            recorded["m"],
            rtol=1e-9,
            atol=1e-10
        )

        np.testing.assert_allclose(
            target,
            recorded["target"],
            rtol=1e-9,
            atol=1e-10
        )

        assert (
            int(action)
            == recorded["action"]
        )

        update_count += 1

        return original_update(
            x, action, target
        )

    with override_method(
        world,
        "transition",
        transition
    ):

        with override_method(
            adam.world_model,
            "update",
            update
        ):

            result = adam.advance(
                steps,
                learning,
                budget
            )

    assert len(records) == result["age"]

    if learning:

        assert update_count == len(records)

    else:

        assert update_count == 0

        assert_same_state(
            before,
            parameter_state(adam)
        )

    # Consecutive records supply the actual
    # next pre-action neural representation.
    #
    # A nonterminal final transition without a
    # recorded next state is excluded from TD replay.

    replayable = []

    for i, record in enumerate(records):

        e = dict(record)

        if record["terminal"]:

            e["next_m"] = np.zeros(
                MODEL_DIM
            )

        elif i+1 < len(records):

            e["next_m"] = (
                records[i+1]["m"].copy()
            )

        else:

            continue

        replayable.append(e)

    return result, records, replayable


# =====================================================
# 5. REPRODUCE TRAINED AEON
# =====================================================

def prepare(seed, world_seed, budget):

    calibration = homeo.calibrate(
        seed, budget
    )

    adam = homeo.ResidualADAM(
        seed,
        world_seed,
        "ADAM_TRINITY",
        calibration
    )

    assert adam.neural

    assert adam.W.shape == (4, 36)
    assert adam.V.shape == (4, 74)

    assert (
        adam.world_model.W.shape
        == (4, 101, 10)
    )

    result, records, archive = (
        record_life(
            adam,
            homeo.JUVENILE,
            True,
            budget
        )
    )

    assert result["age"] == homeo.JUVENILE

    assert len(archive) >= 100

    print(
        "Juvenile:",
        result["age"],
        "| replayable transitions:",
        len(archive),
        flush=True
    )

    return adam, archive


# =====================================================
# 6. ACTION VALUES FROM ARCHIVED FEATURES
# =====================================================

def action_features(adam, m):

    z = m[BASE_DIM:-1]

    prediction = (
        adam.world_model.predict_all(m)
    ).copy()

    assert prediction.shape == (4, 10)

    # Same bounded prediction representation
    # as HOMEOSTASIS.

    prediction[:, :9] = np.clip(
        prediction[:, :9],
        0.0, 1.0
    )

    prediction[:, 9] = np.clip(
        prediction[:, 9],
        -1.0, 1.0
    )

    prediction /= np.sqrt(10)

    return np.column_stack((
        np.broadcast_to(z, (4, N)),
        prediction
    ))


def archived_values(adam, m):

    x = m[:BASE_DIM]

    features = action_features(
        adam, m
    )

    base = adam.W @ x

    residual = np.einsum(
        "ad,ad->a",
        adam.V,
        features
    )

    q = base + INFLUENCE*residual

    finite(q, features)

    return q, features


# =====================================================
# 7. OFFLINE EXPECTED SARSA + RLS
# =====================================================

def replay_update(adam, experience):

    m = experience["m"]

    action = experience["action"]

    reward = experience["reward"]

    x = m[:BASE_DIM]

    q, features = archived_values(
        adam, m
    )

    f = features[action].copy()

    if experience["terminal"]:

        future = 0.0

    else:

        q_next, _ = archived_values(
            adam,
            experience["next_m"]
        )

        policy = homeo.original.policy(
            q_next,
            "softmax"
        )

        future = float(
            policy @ q_next
        )

    delta = (
        reward
        + GAMMA*future
        - q[action]
    )

    adam.W[action] += (
        ALPHA*delta*x
        / max(1.0, float(x @ x))
    )

    adam.V[action] += (
        ALPHA*INFLUENCE*delta*f
        / max(1.0, float(f @ f))
    )

    # Existing action-conditioned RLS model.
    # The target is a real recorded outcome.

    adam.world_model.update(
        m,
        action,
        experience["target"]
    )

    finite(
        adam.W,
        adam.V,
        adam.world_model.W,
        adam.world_model.P
    )

    return float(delta)


# =====================================================
# 8. ASSOCIATIVE MEMORY-GUIDED REPLAY
# =====================================================

def free_recall(M, initial, steps=48):

    state = initial.copy()

    stable_steps = 0

    for _ in range(steps):

        field = M @ state

        next_state = np.where(
            field > 1e-12,
            1,

            np.where(
                field < -1e-12,
                -1,
                state
            )
        ).astype(np.int8)

        if np.array_equal(
            next_state, state
        ):

            stable_steps += 1

        else:

            stable_steps = 0

        state = next_state

        if stable_steps >= 3:

            return state, True

    return state, False


def associative_indices(
    adam,
    archive,
    count,
    rng,
    budget
):

    """
    Generate associative query patterns using
    AEON's learned memory matrix.

    Match each generated representation to
    archived RATE features.

    No imaginary outcome is introduced.
    """

    M = adam.memory.W.copy()

    projection = (
        adam.feature_map.rate_projection
    )

    assert M.shape == (64, 64)

    assert projection.shape == (64, 16)

    # AEON's final 16 neural features are
    # the projected associative/rate code.

    Z = np.stack([
        e["m"][BASE_DIM+48:BASE_DIM+64]
        for e in archive
    ])

    Z /= np.maximum(
        np.linalg.norm(
            Z, axis=1,
            keepdims=True
        ),
        1e-12
    )

    indices = []

    stable_count = 0
    accepted_count = 0

    similarities = []

    for i in range(count):

        if i % 16 == 0:

            budget.check()

        initial = rng.choice(
            [-1, 1], size=N
        ).astype(np.int8)

        recalled, stable = free_recall(
            M, initial
        )

        stable_count += int(stable)

        query = np.tanh(
            recalled @ projection
        )

        qnorm = np.linalg.norm(query)

        if stable and qnorm > 1e-12:

            scores = Z @ (
                query / qnorm
            )

            highest = float(
                scores.max()
            )

            similarities.append(
                highest
            )

            if highest >= 0.80:

                ties = np.flatnonzero(
                    np.isclose(
                        scores,
                        highest,
                        atol=1e-10,
                        rtol=0
                    )
                )

                index = int(
                    rng.choice(ties)
                )

                accepted_count += 1

                indices.append(index)

                continue

        # Equal-budget fallback.
        # A failed memory query must not
        # reduce the number of replay updates.

        indices.append(
            int(rng.integers(len(archive)))
        )

    diagnostics = {
        "stable_queries": stable_count,

        "accepted_queries": accepted_count,

        "fallback_queries":
            count-accepted_count,

        "mean_query_similarity":
            float(np.mean(similarities))
            if similarities else 0.0
    }

    return np.asarray(indices), diagnostics


# =====================================================
# 9. OFFLINE PHASE INTEGRITY
# =====================================================

def physical_state(adam):

    world = adam.trial.world

    return {
        "age":
            np.asarray(world.age),

        "energy":
            np.asarray(world.energy),

        "position":
            np.asarray(world.position).copy(),

        "food_eaten":
            np.asarray(world.food_eaten),

        "base_features":
            adam.trial.x.copy(),

        "neural_features":
            adam.z.copy(),

        "associative_weights":
            adam.memory.W.copy(),

        "chronos":
            np.asarray(
                adam.brain.chronos.x
            ).copy(),

        "equinox":
            np.asarray(
                adam.brain.equinox.brain.z
            ).copy(),

        "rate":
            np.asarray(
                adam.brain.rate.brain.r
            ).copy()
    }


def run_offline(
    adam,
    experiences,
    budget
):

    before = physical_state(adam)

    parameters_before = parameter_state(
        adam
    )

    errors = []

    for i, experience in enumerate(
        experiences
    ):

        if i % 16 == 0:

            budget.check()

        delta = replay_update(
            adam, experience
        )

        errors.append(abs(delta))

    assert_same_state(
        before,
        physical_state(adam)
    )

    after = parameter_state(adam)

    return {
        "updates": len(experiences),

        "mean_absolute_td_error":
            float(np.mean(errors))
            if errors else 0.0,

        "base_change":
            float(np.linalg.norm(
                after["base"]
                - parameters_before["base"]
            )),

        "residual_change":
            float(np.linalg.norm(
                after["residual"]
                - parameters_before["residual"]
            )),

        "world_change":
            float(np.linalg.norm(
                after["prediction"]
                - parameters_before["prediction"]
            )),

        "offline_integrity": 1
    }


# =====================================================
# 10. MATCHED PREDICTION EVALUATION
# =====================================================

def prediction_error(adam, records):

    errors = []

    for record in records:

        predictions = (
            adam.world_model.predict_all(
                record["m"]
            )
        )

        prediction = predictions[
            record["action"]
        ]

        errors.append(
            prediction - record["target"]
        )

    E = np.asarray(errors)

    finite(E)

    return {
        "sensor_mse":
            float(np.mean(E[:, :9]**2)),

        "reward_mse":
            float(np.mean(E[:, 9]**2)),

        "evaluation_transitions":
            len(records)
    }


def adult_metrics(result, records):

    return {
        "age": int(result["age"]),

        "survived":
            int(result["survived"]),

        "mean_energy":
            float(np.mean([
                r["energy"]
                for r in records
            ])),

        "food":
            sum(
                r["ate"]
                for r in records
            )
    }


# =====================================================
# 11. COMPLETE MATCHED EXPERIMENT
# =====================================================

def run_seed(seed, config, budget):

    world_seed = 48000 + seed

    rng = np.random.default_rng(
        seed + 92000
    )

    checkpoint, archive = prepare(
        seed, world_seed, budget
    )

    # ---------------------------------------------
    # Reference evaluation.
    #
    # These records are NOT used for replay.
    # Every world model is evaluated on the
    # same features and actual consequences.
    # ---------------------------------------------

    reference = deepcopy(checkpoint)

    baseline_result, baseline_records, _ = (
        record_life(
            reference,
            homeo.ADULT,
            False,
            budget
        )
    )

    # ---------------------------------------------
    # Additional actual experience control.
    #
    # A separate frozen organism collects
    # transitions under a different RNG stream.
    # Only its data are transferred.
    # ---------------------------------------------

    extra = deepcopy(checkpoint)

    extra.trial.rng = np.random.default_rng(
        seed + 93000
    )

    _, _, extra_archive = record_life(
        extra,
        config["replay_updates"] + 1,
        False,
        budget
    )

    # Match offline update counts.
    # The extra-real branch can die early.

    count = min(
        config["replay_updates"],
        len(archive),
        len(extra_archive)
    )

    if count == 0:

        raise RuntimeError(
            "No matched replayable experiences"
        )

    if count < config["replay_updates"]:

        print(
            "WARNING: reduced matched update "
            f"budget to {count}",
            flush=True
        )

    # Chronological contiguous archive segment.

    start = int(
        rng.integers(
            0, len(archive)-count+1
        )
    )

    pool = archive[
        start:start+count
    ]

    shuffled_indices = rng.permutation(
        count
    )

    uniform_indices = rng.integers(
        count, size=count
    )

    associated, association_info = (
        associative_indices(
            checkpoint,
            pool,
            count,
            rng,
            budget
        )
    )

    sequences = {
        "NO_REPLAY": [],

        "ORDERED": pool,

        "SHUFFLED": [
            pool[i]
            for i in shuffled_indices
        ],

        "UNIFORM": [
            pool[i]
            for i in uniform_indices
        ],

        "ASSOCIATIVE": [
            pool[i]
            for i in associated
        ],

        "EXTRA_REAL":
            extra_archive[:count]
    }

    outcomes = []
    replay_rows = []

    for condition in CONDITIONS:

        budget.check()

        adam = deepcopy(checkpoint)

        offline = run_offline(
            adam,
            sequences[condition],
            budget
        )

        expected_updates = (
            0 if condition == "NO_REPLAY"
            else count
        )

        assert (
            offline["updates"]
            == expected_updates
        )

        errors = prediction_error(
            adam,
            baseline_records
        )

        replay_rows.append({
            "seed": seed,
            "world_seed": world_seed,
            "condition": condition,

            **offline,
            **errors,

            "matched_budget": count,

            "stable_queries":
                association_info[
                    "stable_queries"
                ]
                if condition == "ASSOCIATIVE"
                else 0,

            "accepted_queries":
                association_info[
                    "accepted_queries"
                ]
                if condition == "ASSOCIATIVE"
                else 0,

            "fallback_queries":
                association_info[
                    "fallback_queries"
                ]
                if condition == "ASSOCIATIVE"
                else 0,

            "mean_query_similarity":
                association_info[
                    "mean_query_similarity"
                ]
                if condition == "ASSOCIATIVE"
                else 0.0
        })

        for phase, learning in (
            ("frozen", False),
            ("adaptive", True)
        ):

            budget.check()

            if (
                condition == "NO_REPLAY"
                and phase == "frozen"
            ):

                result = baseline_result

                records = baseline_records

            else:

                evaluation = deepcopy(adam)

                result, records, _ = (
                    record_life(
                        evaluation,
                        homeo.ADULT,
                        learning,
                        budget
                    )
                )

            metrics = adult_metrics(
                result, records
            )

            outcomes.append({
                "seed": seed,
                "world_seed": world_seed,
                "condition": condition,
                "phase": phase,
                "updates": expected_updates,
                **metrics
            })

            print(
                f"{condition:12s} "
                f"{phase:8s} | "
                f"age {metrics['age']:3d} | "
                f"energy "
                f"{metrics['mean_energy']:.2f} | "
                f"food {metrics['food']:3d}",
                flush=True
            )

        print(
            f"  Prediction: "
            f"sensor MSE "
            f"{errors['sensor_mse']:.6f} | "
            f"reward MSE "
            f"{errors['reward_mse']:.6f}",
            flush=True
        )

    return outcomes, replay_rows


# =====================================================
# 12. SUMMARY AND PAIRED COMPARISONS
# =====================================================

def summarize(outcomes):

    groups = []

    for phase in ("frozen", "adaptive"):

        for condition in CONDITIONS:

            rows = [
                r for r in outcomes

                if r["condition"] == condition
                and r["phase"] == phase
            ]

            if not rows:
                continue

            groups.append({
                "condition": condition,
                "phase": phase,
                "seeds": len(rows),

                "mean_age":
                    float(np.mean([
                        r["age"] for r in rows
                    ])),

                "survival":
                    float(np.mean([
                        r["survived"] for r in rows
                    ])),

                "mean_energy":
                    float(np.mean([
                        r["mean_energy"]
                        for r in rows
                    ])),

                "food_per_100_steps":
                    100.0 * sum(
                        r["food"] for r in rows
                    ) / max(
                        1, sum(
                            r["age"] for r in rows
                        )
                    )
            })

    return groups


def paired_comparisons(outcomes):

    lookup = {
        (
            r["seed"],
            r["phase"],
            r["condition"]
        ): r

        for r in outcomes
    }

    seeds = sorted({
        r["seed"] for r in outcomes
    })

    pairs = [
        (c, "NO_REPLAY")
        for c in CONDITIONS
        if c != "NO_REPLAY"
    ]

    pairs.extend([
        ("ORDERED", "SHUFFLED"),
        ("ASSOCIATIVE", "UNIFORM"),
        ("ASSOCIATIVE", "EXTRA_REAL"),
        ("ORDERED", "EXTRA_REAL")
    ])

    results = []

    for phase in ("frozen", "adaptive"):

        for candidate, control in pairs:

            for metric in (
                "age",
                "survived",
                "mean_energy"
            ):

                difference = np.asarray([
                    lookup[
                        seed, phase, candidate
                    ][metric]

                    - lookup[
                        seed, phase, control
                    ][metric]

                    for seed in seeds
                ])

                results.append({
                    "candidate": candidate,
                    "control": control,
                    "phase": phase,
                    "metric": metric,

                    "mean_difference":
                        float(difference.mean()),

                    "wins":
                        int(np.sum(
                            difference > 1e-10
                        )),

                    "ties":
                        int(np.sum(
                            np.abs(difference)
                            <= 1e-10
                        )),

                    "losses":
                        int(np.sum(
                            difference < -1e-10
                        )),

                    "seeds": len(seeds)
                })

    return results


def prediction_summary(rows):

    result = []

    for condition in CONDITIONS:

        group = [
            r for r in rows
            if r["condition"] == condition
        ]

        if not group:
            continue

        result.append({
            "condition": condition,
            "seeds": len(group),

            "mean_sensor_mse":
                float(np.mean([
                    r["sensor_mse"]
                    for r in group
                ])),

            "mean_reward_mse":
                float(np.mean([
                    r["reward_mse"]
                    for r in group
                ])),

            "mean_updates":
                float(np.mean([
                    r["updates"]
                    for r in group
                ]))
        })

    return result


# =====================================================
# 13. CHECKPOINT RESULTS
# =====================================================

def save_results(
    output,
    outcomes,
    replay_rows,
    completed,
    config,
    start,
    budget_stopped=False
):

    summary = summarize(outcomes)

    paired = (
        paired_comparisons(outcomes)
        if outcomes else []
    )

    predictions = prediction_summary(
        replay_rows
    )

    write_csv(
        output / "lifetimes.csv",
        outcomes
    )

    write_csv(
        output / "replay_diagnostics.csv",
        replay_rows
    )

    write_csv(
        output / "summary.csv",
        summary
    )

    write_csv(
        output / "paired.csv",
        paired
    )

    write_csv(
        output / "prediction_summary.csv",
        predictions
    )

    decision = {
        "experiment": "DREAM-0002",
        "name": "ECHO",

        "requested_seeds":
            config["seeds"],

        "completed_seeds": completed,

        "complete":
            completed == config["seeds"],

        "budget_stopped":
            budget_stopped,

        "elapsed_seconds":
            time.perf_counter()-start,

        "summary": summary,

        "prediction_summary":
            predictions,

        "primary_comparisons": [
            r for r in paired

            if r["phase"] == "frozen"

            and r["metric"] in (
                "age", "survived"
            )
        ]
    }

    temporary = output / "decision.tmp"

    temporary.write_text(
        json.dumps(decision, indent=4),
        encoding="utf-8"
    )

    temporary.replace(
        output / "decision.json"
    )


# =====================================================
# 14. MATHEMATICAL CONTROL
# =====================================================

def self_test():

    rng = np.random.default_rng(7)

    p = rng.choice(
        [-1, 1], size=N
    ).astype(np.int8)

    M = np.outer(
        p, p
    ).astype(float) / N

    np.fill_diagonal(M, 0)

    corrupted = p.copy()

    corrupted[:8] *= -1

    recalled, stable = free_recall(
        M, corrupted
    )

    assert stable

    assert np.array_equal(
        recalled, p
    )

    recalled, stable = free_recall(
        np.zeros_like(M),
        corrupted
    )

    assert stable

    assert np.array_equal(
        recalled, corrupted
    )

    q = np.zeros(4)

    policy = homeo.original.policy(
        q, "softmax"
    )

    np.testing.assert_allclose(
        policy, np.full(4, 0.25)
    )

    print("Mathematical controls passed.")


# =====================================================
# 15. MAIN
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
            "%Y%m%d-%H%M%S-%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    (output / "config.json").write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    start = time.perf_counter()

    budget = p3.RuntimeBudget(
        config["seconds"]
    )

    print("\n=== DREAM-0002: ECHO ===")

    self_test()

    outcomes = []
    replay_rows = []
    completed = []

    save_results(
        output,
        outcomes,
        replay_rows,
        completed,
        config,
        start
    )

    stopped = False

    for seed in config["seeds"]:

        print(
            f"\n=== BRAIN SEED {seed} ===",
            flush=True
        )

        try:

            lives, diagnostics = run_seed(
                seed, config, budget
            )

        except Exception as error:

            if (
                type(error).__name__
                == "BudgetExceeded"
            ):

                stopped = True

                print(
                    "Runtime budget reached.",
                    flush=True
                )

                break

            raise

        outcomes.extend(lives)

        replay_rows.extend(
            diagnostics
        )

        completed.append(seed)

        save_results(
            output,
            outcomes,
            replay_rows,
            completed,
            config,
            start
        )

    save_results(
        output,
        outcomes,
        replay_rows,
        completed,
        config,
        start,
        budget_stopped=stopped
    )

    print("\n=== ECHO SUMMARY ===")

    for row in summarize(outcomes):

        print(
            f"{row['condition']:12s} "
            f"{row['phase']:8s} | "
            f"Age {row['mean_age']:.2f} | "
            f"Survival "
            f"{100*row['survival']:.2f}% | "
            f"Energy {row['mean_energy']:.2f}"
        )

    print(
        "\nCompleted seeds:",
        completed
    )

    print(
        "Elapsed:",
        round(
            time.perf_counter()-start,
            3
        ),
        "seconds"
    )

    print("Results:", output)


if __name__ == "__main__":
    main()
