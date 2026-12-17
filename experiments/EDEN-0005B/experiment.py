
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


# Reuse the validated EDEN-0005 architecture.

spec = importlib.util.spec_from_file_location(
    "eden5",
    ROOT / "experiments"
    / "EDEN-0005" / "experiment.py"
)

eden5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eden5)

nav = eden5.nav


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

WORLD_SEEDS = range(43000, 43020)
PROBE_SEEDS = range(44000, 44020)

JUVENILE_STEPS = 600
ADULT_STEPS = 300

INITIAL_ENERGY = 60.0
SUPPORT_FLOOR = 60.0

FOOD_ENERGY = 18.0
METABOLISM = 1.0
COLLISION_COST = 0.2

EPSILON = 0.20
GAMMA = nav.GAMMA

SURVIVAL_REWARD = 0.05
DEATH_PENALTY = 1.0

REWARD_MODES = [
    "frozen",
    "clipped",
    "flux",
    "flux_death",
    "survival",
    "shaped_survival"
]

ROWS = []


# ==========================================
# 1. PHYSIOLOGICAL ENVIRONMENT
# ==========================================

class DevelopmentalWorld(EdenLife):

    FOOD_ENERGY = FOOD_ENERGY

    def __init__(self, seed, juvenile_steps):

        super().__init__(
            seed=seed,
            max_age=juvenile_steps + ADULT_STEPS
        )

        self.energy = INITIAL_ENERGY

        self.juvenile_steps = juvenile_steps
        self.total_support = 0.0

    def transition(self, action):

        age_before = self.age

        old_energy = self.energy
        old_food = self.food_eaten
        old_collisions = self.collisions

        observation, _, done = self.step(action)

        ate = self.food_eaten > old_food

        collision = (
            self.collisions > old_collisions
        )

        # Record natural physiological consequences
        # before providing developmental support.

        natural_energy = self.energy

        support = 0.0

        if age_before < self.juvenile_steps:

            assert self.alive, (
                "Unexpected juvenile starvation"
            )

            support = max(
                0.0,
                SUPPORT_FLOOR - self.energy
            )

            self.energy += support
            self.total_support += support

        assert 0.0 <= self.energy <= 100.0

        return {
            "observation": observation,
            "done": done,
            "alive": self.alive,
            "ate": ate,
            "collision": collision,
            "old_energy": old_energy,
            "natural_energy": natural_energy,
            "new_energy": self.energy,
            "support": support
        }


# ==========================================
# 2. ALTERNATIVE LEARNING SIGNALS
# ==========================================

def calculate_reward(mode, transition):

    old = transition["old_energy"]

    natural = transition["natural_energy"]

    new = transition["new_energy"]

    alive = transition["alive"]

    ate = float(transition["ate"])

    collision = float(
        transition["collision"]
    )

    # Support is excluded from metabolic flux.

    flux = (
        FOOD_ENERGY * ate
        - METABOLISM
        - COLLISION_COST * collision
    ) / FOOD_ENERGY

    if mode == "clipped":

        return (
            natural - old
        ) / FOOD_ENERGY

    if mode == "flux":

        return flux

    if mode == "flux_death":

        return (
            flux
            - DEATH_PENALTY * float(not alive)
        )

    if mode == "survival":

        return (
            SURVIVAL_REWARD * float(alive)
        )

    if mode == "shaped_survival":

        old_phi = old / 100.0

        # Use the actual successor state,
        # including developmental support.
        # Terminal potential is always zero.

        next_phi = (
            new / 100.0
            if alive
            else 0.0
        )

        return (
            SURVIVAL_REWARD * float(alive)
            + GAMMA * next_phi
            - old_phi
        )

    if mode == "frozen":

        return 0.0

    raise ValueError(mode)


# ==========================================
# 3. IMPLEMENTATION VALIDATION
# ==========================================

def self_test():

    nav.self_test()

    # A food item at nearly full energy.
    transition = {
        "old_energy": 95.0,
        "natural_energy": 100.0,
        "new_energy": 100.0,
        "alive": True,
        "ate": True,
        "collision": False,
        "support": 0.0
    }

    assert np.isclose(
        calculate_reward(
            "clipped", transition
        ),
        5.0 / 18.0
    )

    assert np.isclose(
        calculate_reward(
            "flux", transition
        ),
        17.0 / 18.0
    )

    # Verify terminal potential and penalty.

    terminal = {
        "old_energy": 1.0,
        "natural_energy": 0.0,
        "new_energy": 0.0,
        "alive": False,
        "ate": False,
        "collision": False,
        "support": 0.0
    }

    assert np.isclose(
        calculate_reward(
            "shaped_survival", terminal
        ),
        -0.01
    )

    assert np.isclose(
        calculate_reward(
            "flux_death", terminal
        ),
        -1.0 / 18.0 - DEATH_PENALTY
    )

    # Verify support withdrawal using
    # a completely food-free environment.

    world = DevelopmentalWorld(
        seed=42,
        juvenile_steps=20
    )

    world.food.clear()
    world.MAX_FOOD = 0

    while world.age < 20:

        transition = world.transition(0)

        assert world.alive

        assert world.energy >= SUPPORT_FLOOR

        assert calculate_reward(
            "clipped", transition
        ) < 0.0

    assert world.total_support > 0

    while not world.done:

        transition = world.transition(0)

        assert transition["support"] == 0.0

    assert not world.alive

    print(
        "Reward, metabolism and support "
        "validation passed."
    )


# ==========================================
# 4. ONE CONTINUOUS INDIVIDUAL LIFETIME
# ==========================================

def simulate(
    seed,
    world_seed,
    juvenile_steps,
    reward_mode,
    initial_weights=None,
    learning=True,
    greedy=False
):

    world = DevelopmentalWorld(
        world_seed,
        juvenile_steps
    )

    rng = np.random.default_rng(
        seed * 1000000 + world_seed
    )

    adam = None

    if not greedy:

        adam = eden5.LifetimeADAM(
            seed=seed,
            mode="hybrid",
            initial_weights=initial_weights
        )

    observation = world.observe()

    x = (
        None if adam is None
        else adam.features(
            observation, world.energy
        )
    )

    initial = (
        None if adam is None
        else adam.W.copy()
    )

    developmental_weights = (
        None if initial is None
        else initial.copy()
    )

    developmental_energy = INITIAL_ENERGY

    adult_food = 0
    adult_collisions = 0

    visible_opportunities = 0
    appropriate_movements = 0

    adult_no_food = 0
    adult_visited = set()

    adult_reward = 0.0
    updates = 0

    energies = [world.energy]

    positions = [world.position]

    actions = []

    while not world.done:

        adult = (
            world.age >= juvenile_steps
        )

        if greedy:

            action = nav.greedy_action(
                observation,
                rng
            )

        else:

            action = adam.agent.act(
                x,
                EPSILON,
                rng
            )

        # Behavioural diagnostics:
        # Does ADAM move toward visible food?

        if adult:

            preferred = np.flatnonzero(

                (observation[:4] == 1)
                & (observation[4:8] == 0)
            )

            if len(preferred):

                visible_opportunities += 1

                appropriate_movements += int(
                    action in preferred
                )

            else:

                adult_no_food += 1

            adult_visited.add(world.position)

        tr = world.transition(action)

        reward = calculate_reward(
            reward_mode,
            tr
        )

        if adult:

            adult_food += int(tr["ate"])

            adult_collisions += int(
                tr["collision"]
            )

            adult_reward += reward

        if adam is not None:

            adam.recent_food = float(
                tr["ate"]
            )

            terminal = not tr["alive"]

            next_x = None

            # Compute the next representation
            # exactly once per transition.

            if tr["alive"] and (
                not tr["done"] or learning
            ):

                next_x = adam.features(
                    tr["observation"],
                    world.energy
                )

            if learning:

                adam.agent.learn(
                    x,
                    action,
                    reward,
                    next_x,
                    terminal,
                    EPSILON
                )

                updates += 1

            x = next_x

            # Capture acquired knowledge at
            # the juvenile-to-adult transition.

            if (
                juvenile_steps > 0
                and world.age == juvenile_steps
            ):

                developmental_weights = (
                    adam.W.copy()
                )

                developmental_energy = (
                    world.energy
                )

        observation = tr["observation"]

        energies.append(world.energy)
        positions.append(world.position)
        actions.append(action)

    adult_age = max(
        0,
        world.age - juvenile_steps
    )

    final_weights = (
        None if adam is None
        else adam.W.copy()
    )

    if adam is not None and not learning:

        np.testing.assert_array_equal(
            initial,
            final_weights
        )

    assert len(actions) == world.age

    if juvenile_steps:

        assert world.age >= juvenile_steps

    survival = int(
        world.alive
        and adult_age == ADULT_STEPS
    )

    weight_change = (

        0.0 if adam is None
        else float(np.linalg.norm(
            final_weights - initial
        ))
    )

    row = {

        "age": adult_age,

        "total_age": world.age,

        "survived": survival,

        "food": adult_food,

        "collisions": adult_collisions,

        "final_energy": world.energy,

        "adult_start_energy":
            developmental_energy,

        "support_received":
            world.total_support,

        "weight_change": weight_change,

        "learning_updates": updates,

        "visible_opportunities":
            visible_opportunities,

        "appropriate_movements":
            appropriate_movements,

        "no_visible_food_steps":
            adult_no_food,

        "unique_cells":
            len(adult_visited),

        "adult_reward":
            adult_reward
    }

    return {

        "metrics": row,

        "developmental_weights":
            developmental_weights,

        "final_weights":
            final_weights,

        "energies":
            np.array(energies),

        "positions":
            np.array(positions),

        "actions":
            np.array(actions)
    }


# ==========================================
# 5. DATA STORAGE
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

        "brain_seed": seed,

        "world_seed": world_seed,

        **result["metrics"]
    })


def save_example(
    condition,
    seed,
    result
):

    np.savez_compressed(

        RESULTS / (
            f"{condition}_{seed}_example.npz"
        ),

        energies=result["energies"],

        positions=result["positions"],

        actions=result["actions"],

        developmental_weights=(
            result["developmental_weights"]
        ),

        final_weights=result["final_weights"]
    )


def aggregate(rows):

    age = sum(
        r["age"] for r in rows
    )

    opportunities = sum(
        r["visible_opportunities"]
        for r in rows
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
            ) / max(age, 1)
        ),

        "collisions_per100": (
            100 * sum(
                r["collisions"] for r in rows
            ) / max(age, 1)
        ),

        "food_direction_accuracy": (

            sum(
                r["appropriate_movements"]
                for r in rows
            ) / opportunities

            if opportunities
            else np.nan
        ),

        "mean_adult_start_energy": np.mean([
            r["adult_start_energy"]
            for r in rows
        ]),

        "mean_support": np.mean([
            r["support_received"]
            for r in rows
        ]),

        "mean_unique_cells": np.mean([
            r["unique_cells"] for r in rows
        ]),

        "mean_weight_change": np.mean([
            r["weight_change"]
            for r in rows
        ])
    }


# ==========================================
# 6. ENVIRONMENT AND RETENTION CONTROLS
# ==========================================

def controls():

    print("\n=== ENVIRONMENT CONTROLS ===")

    for seed in SEEDS:

        for world_seed in WORLD_SEEDS:

            result = simulate(
                seed,
                world_seed,
                juvenile_steps=0,
                reward_mode="frozen",
                learning=False,
                greedy=True
            )

            record(
                "adult",
                "greedy",
                seed,
                world_seed,
                result
            )

        for probe_seed in PROBE_SEEDS:

            # Zero-weight hybrid is a uniform
            # random policy, as validated in
            # EDEN-0005.

            result = simulate(
                seed,
                probe_seed,
                juvenile_steps=0,
                reward_mode="frozen",
                learning=False
            )

            # Same untrained reference for
            # both checkpoint evaluations.

            for phase in (
                "probe_juvenile",
                "probe_final"
            ):

                record(
                    phase,
                    "untrained",
                    seed,
                    probe_seed,
                    result
                )


# ==========================================
# 7. PRIMARY EXPERIMENT
# ==========================================

def experiment():

    for juvenile_steps in (
        0, JUVENILE_STEPS
    ):

        protocol = (

            "ordinary"
            if juvenile_steps == 0
            else "protected"
        )

        for reward_mode in REWARD_MODES:

            condition = (
                f"{protocol}_{reward_mode}"
            )

            learning = (
                reward_mode != "frozen"
            )

            print(
                f"\n=== {condition.upper()} ===",
                flush=True
            )

            for seed in SEEDS:

                seed_rows = []

                final_checkpoints = []
                juvenile_checkpoints = []

                for world_seed, probe_seed in zip(
                    WORLD_SEEDS,
                    PROBE_SEEDS
                ):

                    result = simulate(
                        seed,
                        world_seed,
                        juvenile_steps,
                        reward_mode,
                        learning=learning
                    )

                    record(
                        "adult",
                        condition,
                        seed,
                        world_seed,
                        result
                    )

                    seed_rows.append(
                        result["metrics"]
                    )

                    final_checkpoints.append(
                        result["final_weights"]
                    )

                    juvenile_checkpoints.append(
                        result[
                            "developmental_weights"
                        ]
                    )

                    if world_seed == WORLD_SEEDS[0]:

                        save_example(
                            condition,
                            seed,
                            result
                        )

                    if not learning:
                        continue

                    # Evaluate knowledge acquired
                    # during the full lifetime.

                    probe = simulate(

                        seed,

                        probe_seed,

                        juvenile_steps=0,

                        reward_mode="frozen",

                        initial_weights=(
                            result["final_weights"]
                        ),

                        learning=False
                    )

                    record(
                        "probe_final",
                        condition,
                        seed,
                        probe_seed,
                        probe
                    )

                    # Separately test knowledge
                    # acquired before adulthood.

                    if juvenile_steps:

                        probe = simulate(

                            seed,

                            probe_seed,

                            juvenile_steps=0,

                            reward_mode="frozen",

                            initial_weights=result[
                                "developmental_weights"
                            ],

                            learning=False
                        )

                        record(
                            "probe_juvenile",
                            condition,
                            seed,
                            probe_seed,
                            probe
                        )

                np.savez_compressed(

                    RESULTS / (
                        f"{condition}_{seed}"
                        "_checkpoints.npz"
                    ),

                    world_seeds=np.array(
                        list(WORLD_SEEDS)
                    ),

                    developmental_weights=np.stack(
                        juvenile_checkpoints
                    ),

                    final_weights=np.stack(
                        final_checkpoints
                    )
                )

                m = aggregate(seed_rows)

                print(

                    f"Seed {seed} | "

                    f"Adult age: "
                    f"{m['mean_age']:.2f} | "

                    f"Survival: "
                    f"{m['survival']:.2%} | "

                    f"Food/100: "
                    f"{m['food_per100']:.2f} | "

                    f"Food direction: "
                    f"{m['food_direction_accuracy']:.2%}",

                    flush=True
                )


# ==========================================
# 8. MATCHED COMPARISONS
# ==========================================

def paired(phase, candidate, control):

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

    differences = np.array([

        a[k]["age"] - b[k]["age"]

        for k in keys
    ])

    survival_diff = np.mean([

        a[k]["survived"] - b[k]["survived"]

        for k in keys
    ])

    mean_by_seed = {}

    for seed in SEEDS:

        mean_by_seed[seed] = float(np.mean([

            a[k]["age"] - b[k]["age"]

            for k in keys
            if k[0] == seed
        ]))

    print(
        f"\n{phase}: "
        f"{candidate} vs {control}"
    )

    print("Mean age difference:",
          differences.mean())

    print("Survival difference:",
          f"{100 * survival_diff:+.2f} pp")

    print(

        "Wins / ties / losses:",

        int((differences > 0).sum()),

        int((differences == 0).sum()),

        int((differences < 0).sum())
    )

    print(
        "Age advantage by seed:",
        mean_by_seed
    )


# ==========================================
# 9. SUMMARIZE RESULTS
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

        for metric, value in m.items():

            print(
                metric,
                round(float(value), 5)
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

    for protocol in (
        "ordinary",
        "protected"
    ):

        for reward_mode in REWARD_MODES[1:]:

            condition = (
                f"{protocol}_{reward_mode}"
            )

            paired(
                "adult",
                condition,
                f"{protocol}_frozen"
            )

            paired(
                "probe_final",
                condition,
                "untrained"
            )

            if reward_mode != "clipped":

                paired(
                    "adult",
                    condition,
                    f"{protocol}_clipped"
                )

            if protocol == "protected":

                paired(
                    "probe_juvenile",
                    condition,
                    "untrained"
                )

    # Same reward mechanism, different
    # developmental opportunity.
    #
    # Compare only independent adult age,
    # not total age including protection.

    for mode in REWARD_MODES:

        paired(
            "adult",
            f"protected_{mode}",
            f"ordinary_{mode}"
        )

    plot_results(summary)


# ==========================================
# 10. VISUALIZATION
# ==========================================

def plot_results(summary):

    labels = REWARD_MODES

    for metric in ("mean_age", "survival"):

        ordinary = []
        protected = []

        for mode in labels:

            for protocol, values in (

                ("ordinary", ordinary),

                ("protected", protected)
            ):

                item = next(

                    r for r in summary

                    if r["phase"] == "adult"

                    and r["condition"]
                    == f"{protocol}_{mode}"
                )

                values.append(item[metric])

        x = np.arange(len(labels))

        plt.figure(figsize=(12, 6))

        plt.bar(
            x - 0.2,
            ordinary,
            width=0.4,
            label="Ordinary birth"
        )

        plt.bar(
            x + 0.2,
            protected,
            width=0.4,
            label="Protected development"
        )

        plt.xticks(
            x,
            labels,
            rotation=20
        )

        plt.ylabel(metric)

        plt.title(
            "EDEN-0005B — Developmental Learning"
        )

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULTS / f"{metric}.png",
            dpi=150
        )

        plt.close()


# ==========================================
# 11. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== VALIDATION ===")

    self_test()

    controls()

    experiment()

    summarize()

    print(
        "\nElapsed seconds:",
        time.perf_counter() - start
    )

    print("EDEN-0005B completed.")


if __name__ == "__main__":

    main()
