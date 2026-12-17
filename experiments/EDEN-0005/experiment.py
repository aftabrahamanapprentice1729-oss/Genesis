
from pathlib import Path
import sys
import csv
import time
import importlib.util

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden_life import EdenLife


# Reuse the validated EDEN-0004 learner.

OLD = ROOT / "experiments" / "EDEN-0004"

spec = importlib.util.spec_from_file_location(
    "eden4",
    OLD / "experiment.py"
)

nav = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nav)


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

WORLD_SEEDS = range(40000, 40020)

PROBE_SEEDS = range(41000, 41020)

CHALLENGE_SEEDS = range(42000, 42020)

MAX_AGE = 300

SHIFT_AGE = 150

INITIAL_ENERGY = 60.0

FOOD_ENERGY = 18.0

CHALLENGE_FOOD_ENERGY = 15.0

# Keep exploration active throughout life.
EPSILON = 0.20


# ==========================================
# 1. PERSISTENT ENVIRONMENT
# ==========================================

class DevelopmentalEden(EdenLife):

    FOOD_ENERGY = FOOD_ENERGY

    def __init__(self, seed):

        super().__init__(
            seed=seed,
            max_age=MAX_AGE
        )

        self.energy = INITIAL_ENERGY

    def transition(self, action, shift=False):

        # Resource quality changes at midlife.
        # The individual receives no notification.

        if shift and self.age >= SHIFT_AGE:

            self.FOOD_ENERGY = (
                CHALLENGE_FOOD_ENERGY
            )

        old_energy = self.energy
        old_food = self.food_eaten

        observation, _, done = self.step(
            action
        )

        ate_food = (
            self.food_eaten > old_food
        )

        # Fixed reward scale across conditions.

        reward = (
            self.energy - old_energy
        ) / FOOD_ENERGY

        return (
            observation,
            reward,
            done,
            ate_food
        )


# ==========================================
# 2. LIFETIME ADAM
# ==========================================

class LifetimeADAM:

    VERSION = "0.5-PREDICTIVE-LIFE"

    def __init__(
        self,
        seed,
        mode="hybrid",
        initial_weights=None
    ):

        self.mode = mode

        self.agent = nav.PredictiveADAM(
            seed=seed,
            mode=mode,
            rule="expected"
        )

        self.base_features = (
            self.agent.W.shape[1]
        )

        # Three new physiological features.

        self.agent.W = np.zeros((
            4,
            self.base_features + 3
        ))

        if initial_weights is not None:

            initial_weights = np.asarray(
                initial_weights,
                dtype=float
            )

            assert (
                initial_weights.shape
                == self.agent.W.shape
            )

            self.agent.W[:] = initial_weights

        self.initial_weights = (
            self.agent.W.copy()
        )

        self.recent_food = 0.0

        # Reset electrical state once, at birth.

        self.agent.reset_episode()

    @property
    def W(self):

        return self.agent.W

    def features(self, observation, energy):

        # Exactly the same external sensory
        # representation used in EDEN-0004.

        external = self.agent.features(
            observation
        )

        fraction = np.clip(
            energy / 100.0,
            0.0,
            1.0
        )

        internal = 0.5 * np.array([
            fraction,
            float(fraction < 0.30),
            self.recent_food
        ])

        x = np.concatenate([
            external,
            internal
        ])

        assert x.shape == (self.W.shape[1],)

        assert np.all(np.isfinite(x))

        return x

    def act(self, features, rng):

        return self.agent.act(
            features,
            EPSILON,
            rng
        )

    def learn(
        self,
        x,
        action,
        reward,
        next_x,
        terminal
    ):

        return self.agent.learn(
            x,
            action,
            reward,
            next_x,
            terminal,
            EPSILON
        )


# ==========================================
# 3. ACQUIRED NAVIGATION KNOWLEDGE
# ==========================================

def navigation_weights(seed):

    agent = nav.PredictiveADAM(
        seed=seed,
        mode="hybrid",
        rule="expected"
    )

    checkpoint = (
        OLD / "results"
        / f"hybrid_{seed}.npz"
    )

    if checkpoint.exists():

        with np.load(
            checkpoint,
            allow_pickle=False
        ) as data:

            assert str(data["mode"]) == "hybrid"
            assert str(data["rule"]) == "expected"

            assert (
                data["weights"].shape
                == agent.W.shape
            )

            # Confirm that the saved readout
            # belongs to this exact neural core.

            np.testing.assert_array_equal(
                data["core_weights"],
                agent.brain.network.W
            )

            np.testing.assert_array_equal(
                data["core_thresholds"],
                agent.brain.network.v_threshold
            )

            np.testing.assert_array_equal(
                data["input_weights"],
                agent.brain.input_weights
            )

            assert np.isclose(
                data["dt"],
                agent.brain.dt
            )

            assert np.isclose(
                data["decision_ms"],
                agent.brain.decision_ms
            )

            agent.W[:] = data["weights"]

        source = "existing checkpoint"

    else:

        # Additional initialization seeds.
        # Same protocol as EDEN-0004.

        rng = np.random.default_rng(seed)

        for index, map_seed in enumerate(
            range(10000, 10900)
        ):

            progress = min(
                index / 299.0,
                1.0
            )

            epsilon = (
                0.8 * (1.0 - progress)
                + 0.05
            )

            nav.episode(
                agent,
                map_seed,
                rng,
                training=True,
                epsilon=epsilon
            )

        source = "new navigation training"

    # Independently verify navigation on
    # previously unused environment seeds.

    before = agent.W.copy()

    outcomes = []

    for map_seed in range(92000, 92060):

        rng = np.random.default_rng(
            seed * 100000 + map_seed
        )

        result = nav.episode(
            agent,
            map_seed,
            rng,
            training=False,
            epsilon=0.0
        )

        outcomes.append(result[0])

    assert np.array_equal(
        before,
        agent.W
    )

    success = float(np.mean(outcomes))

    print(
        f"Seed {seed} | {source} | "
        f"Navigation success: {success:.2%}",
        flush=True
    )

    # Preserve all 33 external/recurrent
    # weights and initialize internal weights
    # to zero.

    transferred = np.concatenate([
        agent.W,
        np.zeros((4, 3))
    ], axis=1)

    np.savez_compressed(
        RESULTS / f"navigation_{seed}.npz",
        weights=transferred,
        navigation_success=success,
        source=source
    )

    return transferred, success


# ==========================================
# 4. SIMULATE ONE INDIVIDUAL LIFETIME
# ==========================================

def lifetime(
    seed,
    world_seed,
    mode,
    initial_weights=None,
    learn_from=None,
    shift=False
):

    world = DevelopmentalEden(
        seed=world_seed
    )

    rng = np.random.default_rng(
        seed * 1000000 + world_seed
    )

    adam = None

    if mode not in ("random", "greedy"):

        adam = LifetimeADAM(
            seed=seed,
            mode=mode,
            initial_weights=initial_weights
        )

    observation = world.observe()

    x = (
        None if adam is None
        else adam.features(
            observation,
            world.energy
        )
    )

    energies = [world.energy]
    actions = []
    positions = [world.position]
    rewards = []
    food_events = []

    energy_at_shift = np.nan
    post_shift_food = 0

    learning_updates = 0

    while not world.done:

        age_before = world.age

        learning_now = (
            adam is not None
            and learn_from is not None
            and age_before >= learn_from
        )

        if mode == "random":

            # Same sampling method as a
            # zero-weight frozen learner.

            action = int(
                rng.choice(
                    4,
                    p=np.full(4, 0.25)
                )
            )

        elif mode == "greedy":

            action = nav.greedy_action(
                observation,
                rng
            )

        else:

            action = adam.act(x, rng)

        next_obs, reward, done, ate = (
            world.transition(
                action,
                shift=shift
            )
        )

        if age_before >= SHIFT_AGE:

            post_shift_food += int(ate)

        if world.age == SHIFT_AGE:

            if world.alive:

                energy_at_shift = world.energy

        if adam is not None:

            adam.recent_food = float(ate)

            # Death is a true terminal state.
            #
            # Reaching the experimental limit
            # while alive is a time truncation,
            # not biological death.

            terminal = not world.alive

            next_x = None

            if world.alive and (
                not done or learning_now
            ):

                next_x = adam.features(
                    next_obs,
                    world.energy
                )

            if learning_now:

                adam.learn(
                    x,
                    action,
                    reward,
                    next_x,
                    terminal
                )

                learning_updates += 1

            x = next_x

        observation = next_obs

        energies.append(world.energy)
        actions.append(action)
        positions.append(world.position)
        rewards.append(reward)
        food_events.append(int(ate))

    if adam is None:

        weight_change = 0.0
        final_weights = None

    else:

        weight_change = float(
            np.linalg.norm(
                adam.W
                - adam.initial_weights
            )
        )

        final_weights = adam.W.copy()

        if learn_from is None:

            assert np.array_equal(
                adam.initial_weights,
                adam.W
            ), "Frozen weights changed"

    result = {

        "age": world.age,

        "survived": int(
            world.alive
            and world.age == MAX_AGE
        ),

        "food": world.food_eaten,

        "collisions": world.collisions,

        "final_energy": world.energy,

        "weight_change": weight_change,

        "learning_updates": learning_updates,

        "reached_shift": int(
            np.isfinite(energy_at_shift)
        ),

        "energy_at_shift": energy_at_shift,

        "post_shift_food": post_shift_food,

        "post_shift_age": max(
            0,
            world.age - SHIFT_AGE
        ),

        "energies": np.array(energies),

        "actions": np.array(actions),

        "positions": np.array(positions),

        "rewards": np.array(rewards),

        "food_events": np.array(food_events),

        "weights": final_weights
    }

    assert len(result["actions"]) == world.age

    assert (
        len(result["energies"])
        == world.age + 1
    )

    assert 0.0 <= world.energy <= 100.0

    return result


# ==========================================
# 5. RESULT STORAGE
# ==========================================

ROWS = []

METRICS = [
    "age",
    "survived",
    "food",
    "collisions",
    "final_energy",
    "weight_change",
    "learning_updates",
    "reached_shift",
    "energy_at_shift",
    "post_shift_food",
    "post_shift_age"
]


def record(
    phase,
    condition,
    seed,
    world_seed,
    result
):

    row = {
        "phase": phase,
        "condition": condition,
        "brain_seed": seed,
        "world_seed": world_seed
    }

    for metric in METRICS:

        row[metric] = result[metric]

    ROWS.append(row)


def save_example(
    phase,
    condition,
    seed,
    world_seed,
    result
):

    data = {

        "energies": result["energies"],
        "actions": result["actions"],
        "positions": result["positions"],
        "rewards": result["rewards"],
        "food_events": result["food_events"]
    }

    if result["weights"] is not None:

        data["weights"] = result["weights"]

    np.savez_compressed(
        RESULTS / (
            f"{phase}_{condition}_"
            f"{seed}_{world_seed}.npz"
        ),
        **data
    )


def metrics(rows):

    total_age = sum(
        r["age"] for r in rows
    )

    return {

        "mean_age": np.mean([
            r["age"] for r in rows
        ]),

        "survival": np.mean([
            r["survived"] for r in rows
        ]),

        "food_per100": (
            100 * sum(
                r["food"] for r in rows
            ) / max(total_age, 1)
        ),

        "collisions_per100": (
            100 * sum(
                r["collisions"] for r in rows
            ) / max(total_age, 1)
        ),

        "weight_change": np.mean([
            r["weight_change"]
            for r in rows
        ])
    }


# ==========================================
# 6. EXPERIMENT A — LEARNING DURING LIFE
# ==========================================

def experiment_birth(transferred):

    print("\n=== A: LIFETIME ACQUISITION ===")

    conditions = {

        "random":
            ("random", False, False),

        "greedy":
            ("greedy", False, False),

        "hybrid_frozen":
            ("hybrid", False, False),

        "newborn_direct":
            ("direct", True, False),

        "newborn_recurrent":
            ("recurrent", True, False),

        "newborn_hybrid":
            ("hybrid", True, False),

        "experienced_frozen":
            ("hybrid", False, True),

        "experienced_adaptive":
            ("hybrid", True, True)
    }

    newborn_weights = {}

    for seed in SEEDS:

        seed_results = {
            name: []
            for name in conditions
        }

        for world_seed in WORLD_SEEDS:

            outcomes = {}

            for name, settings in (
                conditions.items()
            ):

                mode, learn, experienced = (
                    settings
                )

                result = lifetime(
                    seed,
                    world_seed,
                    mode,
                    initial_weights=(
                        transferred[seed]
                        if experienced
                        else None
                    ),
                    learn_from=(
                        0 if learn else None
                    )
                )

                outcomes[name] = result

                seed_results[name].append(
                    result
                )

                record(
                    "birth",
                    name,
                    seed,
                    world_seed,
                    result
                )

                if world_seed == WORLD_SEEDS[0]:

                    save_example(
                        "birth",
                        name,
                        seed,
                        world_seed,
                        result
                    )

                if name == "newborn_hybrid":

                    newborn_weights[
                        (seed, world_seed)
                    ] = result["weights"].copy()

            # Positive implementation check:
            #
            # Zero action weights must produce
            # the same decisions as random.

            np.testing.assert_array_equal(
                outcomes["random"]["actions"],
                outcomes["hybrid_frozen"]["actions"]
            )

            np.testing.assert_array_equal(
                outcomes["random"]["energies"],
                outcomes["hybrid_frozen"]["energies"]
            )

        for name, results in seed_results.items():

            m = metrics(results)

            print(
                f"{name:23s} | "
                f"Seed {seed} | "
                f"Age {m['mean_age']:7.2f} | "
                f"Survival {m['survival']:.2%} | "
                f"Food/100 {m['food_per100']:.2f}",
                flush=True
            )

        # Save every newborn hybrid's final
        # knowledge, including individuals
        # that died early.

        np.savez_compressed(

            RESULTS / f"newborn_weights_{seed}.npz",

            world_seeds=np.array(
                list(WORLD_SEEDS)
            ),

            weights=np.stack([
                newborn_weights[(seed, w)]
                for w in WORLD_SEEDS
            ])
        )

    return newborn_weights


# ==========================================
# 7. EXPERIMENT B — KNOWLEDGE RETENTION
# ==========================================

def experiment_retention(newborn_weights):

    print("\n=== B: FROZEN RETENTION ===")

    for seed in SEEDS:

        before_results = []
        after_results = []

        for training_map, probe_map in zip(
            WORLD_SEEDS,
            PROBE_SEEDS
        ):

            learned = newborn_weights[
                (seed, training_map)
            ]

            # Both probe organisms start with
            # fresh physiological and electrical
            # states. Only learned weights differ.

            before = lifetime(
                seed,
                probe_map,
                "hybrid",
                initial_weights=np.zeros_like(
                    learned
                ),
                learn_from=None
            )

            after = lifetime(
                seed,
                probe_map,
                "hybrid",
                initial_weights=learned,
                learn_from=None
            )

            before_results.append(before)
            after_results.append(after)

            record(
                "retention",
                "before_learning",
                seed,
                probe_map,
                before
            )

            record(
                "retention",
                "after_learning",
                seed,
                probe_map,
                after
            )

        a = metrics(before_results)
        b = metrics(after_results)

        print(
            f"Seed {seed} | "
            f"Age {a['mean_age']:.2f} "
            f"-> {b['mean_age']:.2f} | "
            f"Survival {a['survival']:.2%} "
            f"-> {b['survival']:.2%}",
            flush=True
        )


# ==========================================
# 8. EXPERIMENT C — CHANGING WORLD
# ==========================================

def experiment_challenge(transferred):

    print("\n=== C: MIDLIFE ADAPTATION ===")

    for seed in SEEDS:

        frozen_results = []
        adaptive_results = []

        for world_seed in CHALLENGE_SEEDS:

            for name in ("random", "greedy"):

                result = lifetime(
                    seed,
                    world_seed,
                    name,
                    shift=True
                )

                record(
                    "challenge",
                    name,
                    seed,
                    world_seed,
                    result
                )

            frozen = lifetime(
                seed,
                world_seed,
                "hybrid",
                initial_weights=transferred[seed],
                learn_from=None,
                shift=True
            )

            adaptive = lifetime(
                seed,
                world_seed,
                "hybrid",
                initial_weights=transferred[seed],
                learn_from=SHIFT_AGE,
                shift=True
            )

            # Both organisms must have exactly
            # the same history before the shift.
            # Learning begins only after it.

            np.testing.assert_array_equal(
                frozen["actions"][:SHIFT_AGE],
                adaptive["actions"][:SHIFT_AGE]
            )

            np.testing.assert_array_equal(
                frozen["energies"][:SHIFT_AGE + 1],
                adaptive["energies"][:SHIFT_AGE + 1]
            )

            record(
                "challenge",
                "experienced_frozen",
                seed,
                world_seed,
                frozen
            )

            record(
                "challenge",
                "experienced_adaptive",
                seed,
                world_seed,
                adaptive
            )

            if frozen["reached_shift"]:

                frozen_results.append(frozen)
                adaptive_results.append(adaptive)

            if world_seed == CHALLENGE_SEEDS[0]:

                save_example(
                    "challenge",
                    "experienced_frozen",
                    seed,
                    world_seed,
                    frozen
                )

                save_example(
                    "challenge",
                    "experienced_adaptive",
                    seed,
                    world_seed,
                    adaptive
                )

        if frozen_results:

            a = metrics(frozen_results)
            b = metrics(adaptive_results)

            print(
                f"Seed {seed} | "
                f"Reached shift: "
                f"{len(frozen_results)}/"
                f"{len(CHALLENGE_SEEDS)} | "
                f"Frozen survival: "
                f"{a['survival']:.2%} | "
                f"Adaptive survival: "
                f"{b['survival']:.2%}",
                flush=True
            )

        else:

            print(
                f"Seed {seed}: no individuals "
                "reached the environmental shift."
            )


# ==========================================
# 9. PAIRED COMPARISONS
# ==========================================

def paired_comparison(
    phase,
    candidate,
    control,
    reached_shift_only=False
):

    def select(name):

        return {

            (r["brain_seed"], r["world_seed"]): r

            for r in ROWS

            if r["phase"] == phase
            and r["condition"] == name
        }

    a = select(candidate)
    b = select(control)

    assert a.keys() == b.keys()

    keys = sorted(a.keys())

    if reached_shift_only:

        keys = [

            k for k in keys

            if b[k]["reached_shift"]
            and a[k]["reached_shift"]
        ]

    if not keys:

        print("No eligible paired individuals")
        return

    differences = np.array([
        a[k]["age"] - b[k]["age"]
        for k in keys
    ])

    survival_difference = np.mean([
        a[k]["survived"] - b[k]["survived"]
        for k in keys
    ])

    print(
        f"\n{phase}: {candidate} "
        f"vs {control}"
    )

    print("Matched pairs:", len(keys))

    print(
        "Mean age difference:",
        differences.mean()
    )

    print(
        "Survival difference:",
        f"{100 * survival_difference:+.2f} pp"
    )

    print(
        "Wins / ties / losses:",
        int(np.sum(differences > 0)),
        int(np.sum(differences == 0)),
        int(np.sum(differences < 0))
    )

    print("Mean age difference by seed:")

    for seed in SEEDS:

        d = [

            a[k]["age"] - b[k]["age"]

            for k in keys

            if k[0] == seed
        ]

        if d:

            print(
                seed,
                round(float(np.mean(d)), 3)
            )


# ==========================================
# 10. AGGREGATE RESULTS
# ==========================================

def summarize():

    with open(
        RESULTS / "lifetimes.csv",
        "w",
        newline=""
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

    print("\n=== FINAL AGGREGATE RESULTS ===")

    for phase, condition in groups:

        rows = [

            r for r in ROWS

            if r["phase"] == phase
            and r["condition"] == condition
        ]

        m = metrics(rows)

        item = {
            "phase": phase,
            "condition": condition,
            "individuals": len(rows),
            **m
        }

        summary.append(item)

        print(f"\n{phase} | {condition}")

        for name, value in m.items():

            print(
                name,
                round(float(value), 5)
            )

        if phase == "challenge":

            reached = [

                r for r in rows

                if r["reached_shift"]
            ]

            print(
                "Reached shift:",
                len(reached)
            )

            if reached:

                print(
                    "Post-shift survival:",
                    np.mean([
                        r["survived"]
                        for r in reached
                    ])
                )

                print(
                    "Mean post-shift age:",
                    np.mean([
                        r["post_shift_age"]
                        for r in reached
                    ])
                )

    with open(
        RESULTS / "summary.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n=== PAIRED ANALYSIS ===")

    paired_comparison(
        "birth",
        "newborn_hybrid",
        "random"
    )

    paired_comparison(
        "birth",
        "newborn_hybrid",
        "newborn_direct"
    )

    paired_comparison(
        "birth",
        "newborn_hybrid",
        "newborn_recurrent"
    )

    paired_comparison(
        "birth",
        "experienced_adaptive",
        "experienced_frozen"
    )

    paired_comparison(
        "retention",
        "after_learning",
        "before_learning"
    )

    paired_comparison(
        "challenge",
        "experienced_adaptive",
        "experienced_frozen",
        reached_shift_only=True
    )

    # Survival curves for the primary
    # lifetime acquisition experiment.

    plt.figure(figsize=(11, 6))

    times = np.arange(MAX_AGE + 1)

    for phase, condition in groups:

        if phase != "birth":
            continue

        rows = [

            r for r in ROWS

            if r["phase"] == phase
            and r["condition"] == condition
        ]

        survival = [

            np.mean([

                (
                    r["age"] > t
                    or (
                        r["age"] == t
                        and r["survived"]
                    )
                )

                for r in rows

            ])

            for t in times
        ]

        plt.plot(
            times,
            survival,
            label=condition
        )

    plt.xlabel("Lifetime step")
    plt.ylabel("Fraction alive")
    plt.title("EDEN-0005 — Lifetime Acquisition")
    plt.ylim(0, 1.05)
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "survival_curves.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 11. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== IMPLEMENTATION VALIDATION ===")

    nav.self_test()

    # In the absence of food, metabolism
    # must eventually terminate a lifetime.

    world = DevelopmentalEden(seed=42)

    world.food.clear()
    world.MAX_FOOD = 0

    while not world.done:

        world.transition(0)

    assert not world.alive

    assert world.age <= INITIAL_ENERGY

    print("Metabolic validation passed.")

    print("\n=== NAVIGATION KNOWLEDGE ===")

    transferred = {}
    successes = []

    for seed in SEEDS:

        weights, success = navigation_weights(
            seed
        )

        transferred[seed] = weights

        successes.append(success)

    print(
        "Mean navigation success:",
        np.mean(successes)
    )

    # Predeclared transfer validation gate.

    assert np.mean(successes) >= 0.65, (
        "Navigation transfer validation failed"
    )

    assert min(successes) >= 0.50, (
        "A navigation seed failed validation"
    )

    newborn_weights = experiment_birth(
        transferred
    )

    experiment_retention(newborn_weights)

    experiment_challenge(transferred)

    summarize()

    print(
        "\nElapsed seconds:",
        time.perf_counter() - start
    )

    print("EDEN-0005 completed.")


if __name__ == "__main__":

    main()
