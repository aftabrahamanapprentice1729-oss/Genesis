
from pathlib import Path
from copy import deepcopy
import sys
import csv
import time
import importlib.util

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Reuse EDEN-0005B instead of rebuilding
# the environment or neural architecture.

spec = importlib.util.spec_from_file_location(
    "eden5b",
    ROOT / "experiments"
    / "EDEN-0005B" / "experiment.py"
)

old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)

nav = old.nav
eden5 = old.eden5

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

WORLD_SEEDS = range(45000, 45010)
PROBE_SEEDS = range(46000, 46010)

JUVENILE = 600
ADULT = 300

ALPHA = nav.ALPHA
GAMMA = nav.GAMMA

TRAIN_POLICIES = ["eps20", "softmax"]

PROBE_POLICIES = [
    "eps0",
    "eps20",
    "eps50",
    "softmax"
]

TEMPERATURE = 0.10

ROWS = []


# ==========================================
# 1. ACTION DISTRIBUTIONS
# ==========================================

def policy(q, name):

    q = np.asarray(q, dtype=float)

    if name == "softmax":

        logits = (q - q.max()) / TEMPERATURE

        p = np.exp(logits)
        p /= p.sum()

    else:

        epsilon = {
            "eps0": 0.0,
            "eps20": 0.20,
            "eps50": 0.50
        }[name]

        p = nav.epsilon_policy(q, epsilon)

    assert np.all(np.isfinite(p))
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0)

    return p


# ==========================================
# 2. GENERALIZED EXPECTED SARSA
# ==========================================

def learn(
    W, x, action, reward,
    next_x, terminal, policy_name
):

    current = float(W[action] @ x)

    future = 0.0

    if not terminal:

        assert next_x is not None

        next_q = W @ next_x

        next_p = policy(
            next_q,
            policy_name
        )

        future = float(next_p @ next_q)

    delta = reward + GAMMA * future - current

    scale = max(1.0, float(x @ x))

    W[action] += ALPHA * delta * x / scale

    if not np.all(np.isfinite(W)):
        raise FloatingPointError(
            "Non-finite weights"
        )

    if np.abs(W).max() > 10000:
        raise FloatingPointError(
            "Possible learning divergence"
        )

    return delta


# ==========================================
# 3. MATHEMATICAL VALIDATION
# ==========================================

def self_test():

    old.self_test()

    for name in PROBE_POLICIES:

        np.testing.assert_allclose(
            policy(np.zeros(4), name),
            np.full(4, 0.25)
        )

    # Numerically stable softmax.
    q = np.array([1000., 999., 998., 997.])

    np.testing.assert_allclose(
        policy(q, "softmax"),
        policy(q - 1000, "softmax")
    )

    # A small value advantage should
    # not immediately dominate softmax.

    p = policy(
        [0.01, 0, 0, 0],
        "softmax"
    )

    assert 0.25 < p[0] < 0.85

    # Confirm our generalized update matches
    # the original EDEN-0004 implementation.

    rng = np.random.default_rng(42)

    W1 = rng.normal(
        0, 0.1, size=(4, 36)
    )

    W2 = W1.copy()

    x = rng.random(36)
    y = rng.random(36)

    d1 = nav.td_update(
        W1, x, 2, 0.5,
        y, False, 0.2, "expected"
    )

    d2 = learn(
        W2, x, 2, 0.5,
        y, False, "eps20"
    )

    np.testing.assert_allclose(W1, W2)

    assert np.isclose(d1, d2)

    print(
        "Exploration and learning validation passed."
    )


# ==========================================
# 4. CONTINUOUS ORGANISM
# ==========================================

class Trial:

    def __init__(
        self,
        seed,
        world_seed,
        juvenile_steps,
        initial_weights=None,
        greedy=False
    ):

        self.world = old.DevelopmentalWorld(
            world_seed,
            juvenile_steps
        )

        self.rng = np.random.default_rng(
            seed * 1000000 + world_seed
        )

        self.greedy = greedy

        self.adam = None

        if not greedy:

            self.adam = eden5.LifetimeADAM(
                seed=seed,
                mode="hybrid",
                initial_weights=initial_weights
            )

        self.observation = self.world.observe()

        self.x = (
            None if greedy
            else self.adam.features(
                self.observation,
                self.world.energy
            )
        )

    @property
    def weights(self):

        return (
            None if self.adam is None
            else self.adam.W
        )

    def advance(
        self,
        steps,
        policy_name,
        learning
    ):

        world = self.world

        start_age = world.age
        start_energy = world.energy

        start_weights = (
            None if self.adam is None
            else self.weights.copy()
        )

        food_before = world.food_eaten
        collision_before = world.collisions

        visible = 0
        correct = 0

        no_food_steps = 0
        no_food_collisions = 0

        no_food_moves = 0
        no_food_revisits = 0

        visited = {world.position}

        entropy = []

        energy_history = [world.energy]

        for _ in range(steps):

            if world.done:
                break

            preferred = np.flatnonzero(

                (self.observation[:4] == 1)
                & (self.observation[4:8] == 0)

            )

            if self.greedy:

                action = nav.greedy_action(
                    self.observation,
                    self.rng
                )

            else:

                p = policy(
                    self.weights @ self.x,
                    policy_name
                )

                action = int(
                    self.rng.choice(4, p=p)
                )

                entropy.append(
                    -np.sum(
                        p * np.log(p + 1e-12)
                    )
                )

            if len(preferred):

                visible += 1
                correct += int(
                    action in preferred
                )

            else:

                no_food_steps += 1

            tr = world.transition(action)

            reward = old.calculate_reward(
                "clipped", tr
            )

            if not len(preferred):

                no_food_collisions += int(
                    tr["collision"]
                )

                if not tr["collision"]:

                    no_food_moves += 1

                    no_food_revisits += int(
                        world.position in visited
                    )

            visited.add(world.position)

            if self.adam is not None:

                self.adam.recent_food = float(
                    tr["ate"]
                )

                terminal = not tr["alive"]

                next_x = None

                # Integrate the next observation
                # exactly once.

                if tr["alive"] and (
                    not tr["done"] or learning
                ):

                    next_x = self.adam.features(
                        tr["observation"],
                        world.energy
                    )

                if learning:

                    learn(
                        self.weights,
                        self.x,
                        action,
                        reward,
                        next_x,
                        terminal,
                        policy_name
                    )

                self.x = next_x

            self.observation = tr["observation"]

            energy_history.append(world.energy)

        age = world.age - start_age

        weight_change = 0.0

        if start_weights is not None:

            weight_change = float(
                np.linalg.norm(
                    self.weights - start_weights
                )
            )

            if not learning:

                np.testing.assert_array_equal(
                    self.weights,
                    start_weights
                )

        return {

            "age": age,

            "survived": int(
                world.alive and age == steps
            ),

            "food": (
                world.food_eaten - food_before
            ),

            "collisions": (
                world.collisions - collision_before
            ),

            "start_energy": start_energy,

            "end_energy": world.energy,

            "visible": visible,

            "correct": correct,

            "no_food_steps": no_food_steps,

            "no_food_collisions":
                no_food_collisions,

            "no_food_moves": no_food_moves,

            "no_food_revisits":
                no_food_revisits,

            "unique_cells": len(visited),

            "entropy": (
                float(np.mean(entropy))
                if entropy else np.nan
            ),

            "weight_change": weight_change,

            "energy_history": np.array(
                energy_history
            )
        }


# ==========================================
# 5. RECORDING AND AGGREGATION
# ==========================================

def record(
    phase,
    condition,
    seed,
    world_seed,
    result
):

    ROWS.append({

        "phase": phase,

        "condition": condition,

        "seed": seed,

        "world_seed": world_seed,

        **{
            k: v
            for k, v in result.items()
            if k != "energy_history"
        }
    })


def ratio(rows, numerator, denominator):

    n = sum(r[numerator] for r in rows)
    d = sum(r[denominator] for r in rows)

    return n / d if d else np.nan


def aggregate(rows):

    return {

        "mean_age": np.mean([
            r["age"] for r in rows
        ]),

        "survival": np.mean([
            r["survived"] for r in rows
        ]),

        "food_per100": (
            100 * ratio(rows, "food", "age")
        ),

        "collisions_per100": (
            100 * ratio(
                rows, "collisions", "age"
            )
        ),

        "food_direction_accuracy": ratio(
            rows, "correct", "visible"
        ),

        "food_visibility": ratio(
            rows, "visible", "age"
        ),

        "no_food_collision_rate": ratio(
            rows,
            "no_food_collisions",
            "no_food_steps"
        ),

        "no_food_revisit_rate": ratio(
            rows,
            "no_food_revisits",
            "no_food_moves"
        ),

        "unique_cells": np.mean([
            r["unique_cells"] for r in rows
        ]),

        "mean_start_energy": np.mean([
            r["start_energy"] for r in rows
        ]),

        "weight_change": np.mean([
            r["weight_change"] for r in rows
        ])
    }


# ==========================================
# 6. MATCHED EXPERIMENTS
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== BRAIN SEED {seed} ===",
            flush=True
        )

        for world_seed, probe_seed in zip(
            WORLD_SEEDS, PROBE_SEEDS
        ):

            # Greedy viability control.

            greedy = Trial(
                seed, world_seed, 0,
                greedy=True
            )

            result = greedy.advance(
                ADULT, "eps20", False
            )

            record(
                "adult", "greedy",
                seed, world_seed, result
            )

            # Protected but untrained control.

            control = Trial(
                seed, world_seed, JUVENILE
            )

            control.advance(
                JUVENILE, "eps20", False
            )

            result = control.advance(
                ADULT, "eps20", False
            )

            record(
                "adult", "protected_frozen",
                seed, world_seed, result
            )

            # Fresh untrained reference.
            # All policies are uniform when
            # their action values are zero.

            probe = Trial(
                seed, probe_seed, 0
            )

            result = probe.advance(
                ADULT, "eps20", False
            )

            record(
                "probe", "untrained",
                seed, probe_seed, result
            )

            for training_policy in TRAIN_POLICIES:

                # One continuous juvenile lifetime.

                juvenile = Trial(
                    seed,
                    world_seed,
                    JUVENILE
                )

                juvenile.advance(
                    JUVENILE,
                    training_policy,
                    True
                )

                assert juvenile.world.alive

                assert (
                    juvenile.world.age
                    == JUVENILE
                )

                juvenile_weights = (
                    juvenile.weights.copy()
                )

                # Exact counterfactual branches.
                # Preserve brain, body, world and RNG.

                adaptive = deepcopy(juvenile)

                frozen = deepcopy(juvenile)

                assert (
                    adaptive.world is not frozen.world
                )

                assert not np.shares_memory(
                    adaptive.weights,
                    frozen.weights
                )

                np.testing.assert_array_equal(
                    adaptive.x,
                    frozen.x
                )

                np.testing.assert_array_equal(
                    adaptive.weights,
                    frozen.weights
                )

                assert (
                    adaptive.world.energy
                    == frozen.world.energy
                )

                a = adaptive.advance(
                    ADULT,
                    training_policy,
                    True
                )

                b = frozen.advance(
                    ADULT,
                    training_policy,
                    False
                )

                record(
                    "adult",
                    training_policy + "_adaptive",
                    seed, world_seed, a
                )

                record(
                    "adult",
                    training_policy + "_frozen",
                    seed, world_seed, b
                )

                np.testing.assert_array_equal(
                    frozen.weights,
                    juvenile_weights
                )

                # Evaluate retained knowledge
                # on fresh worlds using different
                # action-selection strategies.

                checkpoints = {

                    "juvenile":
                        juvenile_weights,

                    "final":
                        adaptive.weights.copy()
                }

                for stage, weights in (
                    checkpoints.items()
                ):

                    for evaluation_policy in (
                        PROBE_POLICIES
                    ):

                        probe = Trial(
                            seed,
                            probe_seed,
                            0,
                            initial_weights=weights
                        )

                        result = probe.advance(
                            ADULT,
                            evaluation_policy,
                            False
                        )

                        name = (

                            training_policy
                            + "_"
                            + stage
                            + "_"
                            + evaluation_policy
                        )

                        record(
                            "probe",
                            name,
                            seed,
                            probe_seed,
                            result
                        )

                # Keep the checkpoints and
                # matched adult energy trajectories.

                np.savez_compressed(

                    RESULTS / (
                        f"{training_policy}_"
                        f"{seed}_{world_seed}.npz"
                    ),

                    juvenile_weights=juvenile_weights,

                    final_weights=adaptive.weights,

                    adaptive_energy=a["energy_history"],

                    frozen_energy=b["energy_history"]
                )

            print(
                f"World {world_seed}: completed",
                flush=True
            )


# ==========================================
# 7. PAIRED ANALYSIS
# ==========================================

def paired(phase, candidate, control):

    def select(name):

        return {

            (r["seed"], r["world_seed"]): r

            for r in ROWS

            if r["phase"] == phase
            and r["condition"] == name
        }

    a = select(candidate)
    b = select(control)

    assert a.keys() == b.keys()

    keys = sorted(a.keys())

    d = np.array([

        a[k]["age"] - b[k]["age"]
        for k in keys
    ])

    survival_difference = np.mean([

        a[k]["survived"] - b[k]["survived"]
        for k in keys
    ])

    print(
        f"\n{phase}: {candidate} vs {control}"
    )

    print("Matched pairs:", len(keys))

    print("Mean age difference:", d.mean())

    print(
        "Survival difference:",
        f"{100 * survival_difference:+.2f} pp"
    )

    print(

        "Wins / ties / losses:",

        int((d > 0).sum()),

        int((d == 0).sum()),

        int((d < 0).sum())
    )

    print("Mean age difference by seed:")

    for seed in SEEDS:

        differences = [

            a[k]["age"] - b[k]["age"]

            for k in keys
            if k[0] == seed
        ]

        print(
            seed,
            round(float(np.mean(differences)), 3)
        )


# ==========================================
# 8. SUMMARY AND PLOTS
# ==========================================

def summarize():

    with open(
        RESULTS / "lifetimes.csv",
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(ROWS[0].keys())
        )

        writer.writeheader()
        writer.writerows(ROWS)

    groups = sorted(set(

        (r["phase"], r["condition"])
        for r in ROWS
    ))

    summary = []

    print("\n=== AGGREGATE RESULTS ===")

    for phase, condition in groups:

        rows = [

            r for r in ROWS

            if r["phase"] == phase
            and r["condition"] == condition
        ]

        m = aggregate(rows)

        summary.append({

            "phase": phase,

            "condition": condition,

            "individuals": len(rows),

            **m
        })

        print(f"\n{phase} | {condition}")

        for name, value in m.items():

            print(
                name,
                round(float(value), 5)
            )

    with open(
        RESULTS / "summary.csv",
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n=== PAIRED ANALYSIS ===")

    for p in TRAIN_POLICIES:

        paired(
            "adult",
            p + "_adaptive",
            p + "_frozen"
        )

        paired(
            "adult",
            p + "_adaptive",
            "protected_frozen"
        )

        paired(
            "adult",
            p + "_frozen",
            "protected_frozen"
        )

        for stage in ("juvenile", "final"):

            for evaluation_policy in PROBE_POLICIES:

                paired(

                    "probe",

                    f"{p}_{stage}_{evaluation_policy}",

                    "untrained"
                )

    paired(
        "adult",
        "softmax_adaptive",
        "eps20_adaptive"
    )

    paired(
        "adult",
        "softmax_frozen",
        "eps20_frozen"
    )

    adult = [
        r for r in summary
        if r["phase"] == "adult"
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(

        [r["condition"] for r in adult],

        [100 * r["survival"] for r in adult]
    )

    plt.ylabel("Adult survival (%)")
    plt.ylim(0, 100)

    plt.xticks(rotation=25)

    plt.title(
        "EDEN-0005C — Knowledge Stability"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / "adult_survival.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 9. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== VALIDATION ===")

    self_test()

    experiment()

    summarize()

    print(
        "\nElapsed seconds:",
        time.perf_counter() - start
    )

    print("EDEN-0005C completed.")


if __name__ == "__main__":
    main()
