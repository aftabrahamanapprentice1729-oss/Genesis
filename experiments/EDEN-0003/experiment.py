from pathlib import Path
import sys
import csv
import time

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden_life import EdenLife
from src.networks.adam_continuous import (
    ContinuousADAM
)


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]

WORLD_SEEDS = range(30000, 30010)

MAX_AGE = 300


class DevelopmentalEden(EdenLife):

    FOOD_ENERGY = 18.0

    def __init__(self, seed):

        super().__init__(
            seed=seed,
            max_age=MAX_AGE
        )

        self.energy = 60.0


# name:
# (architecture, learning, trace retention,
#  reset electrical state)

CONDITIONS = {

    "random":
        ("direct", False, 0.0, False),

    "direct_adaptive":
        ("direct", True, 0.8, False),

    "recurrent_adaptive":
        ("recurrent", True, 0.8, False),

    "hybrid_frozen":
        ("hybrid", False, 0.8, False),

    "hybrid_reset":
        ("hybrid", True, 0.8, True),

    "hybrid_immediate":
        ("hybrid", True, 0.0, False),

    "hybrid_continuous":
        ("hybrid", True, 0.8, False)
}


def lifetime(condition, seed, world_seed):

    mode, learning, decay, reset = (
        CONDITIONS[condition]
    )

    world = DevelopmentalEden(world_seed)

    adam = ContinuousADAM(
        brain_seed=seed,
        individual_seed=seed * 100000 + world_seed,
        mode=mode,
        learning=learning,
        trace_decay=decay,
        reset_brain=reset
    )

    observation = world.observe()

    energies = [world.energy]

    positions = [world.position]

    food_events = []

    actions = []
    entropies = []

    rewards = []

    previous_action = -1
    repeated_actions = 0

    while not world.done:

        # Random baseline and zero-weight frozen
        # policies use identical action probabilities.

        if condition == "random":

            p = np.full(4, 0.25)

            action = int(
                adam.rng.choice(4, p=p)
            )

        else:

            action, p = adam.act(
                observation,
                world.energy
            )

        repeated_actions += int(
            action == previous_action
        )

        previous_action = action

        previous_food = world.food_eaten

        observation, reward, done = (
            world.step(action)
        )

        ate_food = (
            world.food_eaten > previous_food
        )

        adam.feedback(
            reward,
            ate_food
        )

        energies.append(world.energy)
        positions.append(world.position)

        actions.append(action)
        rewards.append(reward)
        food_events.append(int(ate_food))

        entropies.append(
            -np.sum(
                p * np.log(p + 1e-12)
            )
        )

    age = world.age

    weight_change = np.linalg.norm(
        adam.W - adam.initial_weights
    )

    # Average firing rate over all simulated
    # neurons and neural timesteps.

    if adam.neural_steps > 0:

        firing_rate = (
            1000.0 * adam.total_spikes
            / (adam.neural_steps * adam.dt)
        )

    else:

        firing_rate = np.nan

    # Compare food acquisition in the early
    # and late portions of this lifetime.

    split = age // 2

    early_food = (
        100 * sum(food_events[:split])
        / max(1, split)
    )

    late_food = (
        100 * sum(food_events[split:])
        / max(1, age - split)
    )

    result = {

        "age": age,

        "survived": int(
            world.alive
            and age >= MAX_AGE
        ),

        "food": world.food_eaten,

        "collisions": world.collisions,

        "final_energy": world.energy,

        "weight_change": weight_change,

        "entropy": np.mean(entropies),

        "firing_rate": firing_rate,

        "repeat_fraction": (
            repeated_actions
            / max(1, age - 1)
        ),

        "early_food": early_food,

        "late_food": late_food,

        "energies": np.array(energies),

        "positions": np.array(positions),

        "actions": np.array(actions),

        "rewards": np.array(rewards),

        "food_events": np.array(food_events),

        "weights": adam.W.copy()
    }

    return result


start = time.perf_counter()

summary = []

histories = {
    name: [] for name in CONDITIONS
}

for condition in CONDITIONS:

    print(
        f"\n=== {condition.upper()} ===",
        flush=True
    )

    for seed in SEEDS:

        results = []

        for world_seed in WORLD_SEEDS:

            result = lifetime(
                condition,
                seed,
                world_seed
            )

            results.append(result)

            histories[condition].append(
                result["age"]
            )

            summary.append([

                condition,
                seed,
                world_seed,

                result["age"],
                result["survived"],
                result["food"],
                result["collisions"],
                result["final_energy"],
                result["weight_change"],
                result["entropy"],
                result["firing_rate"],
                result["repeat_fraction"],
                result["early_food"],
                result["late_food"]
            ])

            # Save a fixed lifetime example
            # for every condition and seed.

            if world_seed == WORLD_SEEDS[0]:

                np.savez_compressed(

                    RESULTS / (
                        f"{condition}_{seed}.npz"
                    ),

                    energies=result["energies"],
                    positions=result["positions"],
                    actions=result["actions"],
                    rewards=result["rewards"],
                    food_events=result["food_events"],
                    weights=result["weights"]
                )

        print(

            f"Seed {seed} | "

            f"Age: "
            f"{np.mean([r['age'] for r in results]):.2f} | "

            f"Survival: "
            f"{np.mean([r['survived'] for r in results]):.2%} | "

            f"Food: "
            f"{np.mean([r['food'] for r in results]):.2f}",

            flush=True
        )


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([

        "condition",
        "brain_seed",
        "world_seed",

        "age",
        "survived_limit",
        "food",
        "collisions",
        "final_energy",
        "weight_change",
        "entropy",
        "firing_rate_hz",
        "repeated_action_fraction",
        "early_food_per100",
        "late_food_per100"
    ])

    writer.writerows(summary)


print("\n=== AGGREGATE RESULTS ===")

for condition in CONDITIONS:

    rows = np.array([

        row[3:]

        for row in summary

        if row[0] == condition

    ], dtype=float)

    total_age = rows[:, 0].sum()

    print(f"\n{condition}")

    print(
        "Mean age:",
        rows[:, 0].mean()
    )

    print(
        "Median age:",
        np.median(rows[:, 0])
    )

    print(
        "Survival:",
        rows[:, 1].mean()
    )

    print(
        "Food per 100 steps:",
        100 * rows[:, 2].sum()
        / total_age
    )

    print(
        "Collisions per 100 steps:",
        100 * rows[:, 3].sum()
        / total_age
    )

    print(
        "Mean final energy:",
        rows[:, 4].mean()
    )

    print(
        "Weight change:",
        rows[:, 5].mean()
    )

    print(
        "Action entropy:",
        rows[:, 6].mean()
    )

    rates = rows[:, 7]

    valid = rates[np.isfinite(rates)]

    print(

        "Mean firing rate:",

        valid.mean()
        if len(valid)
        else "N/A"
    )

    print(
        "Repeated action fraction:",
        rows[:, 8].mean()
    )

    print(
        "Early food per 100 steps:",
        rows[:, 9].mean()
    )

    print(
        "Late food per 100 steps:",
        rows[:, 10].mean()
    )


# Survival curves

plt.figure(figsize=(10, 6))

ages = np.arange(MAX_AGE + 1)

for condition in CONDITIONS:

    lifetimes = np.array(
        histories[condition]
    )

    survival = [

        np.mean(lifetimes >= age)

        for age in ages
    ]

    plt.plot(
        ages,
        survival,
        label=condition
    )

plt.xlabel("Lifetime steps")
plt.ylabel("Fraction reaching age")
plt.title("EDEN-0003 — Continuous Cognition Baseline")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "survival_curves.png",
    dpi=150
)

plt.close()


print(
    "\nElapsed seconds:",
    time.perf_counter() - start
)

print("EDEN-0003 completed.")