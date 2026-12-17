from pathlib import Path
import sys
import csv
import time

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden_life import EdenLife
from src.networks.adam_reward import RewardADAM


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]

WORLD_SEEDS = range(20000, 20020)

MAX_AGE = 500

MODES = [
    "neural_adaptive",
    "neural_frozen",
    "neural_random_reward",
    "direct_adaptive",
    "random_agent"
]


class LifetimeADAM:

    def __init__(self, seed, encoder,
                 direct=False):

        self.rng = np.random.default_rng(seed)

        self.encoder = encoder
        self.direct = direct

        self.n_inputs = (
            9 if direct
            else encoder.n_inputs
        )

        self.W = self.rng.uniform(
            0.04, 0.08,
            size=(4, self.n_inputs)
        )

        self.initial_weights = self.W.copy()

        self.temperature = 0.20
        self.eta = 0.05

        self.baseline = 0.0
        self.baseline_alpha = 0.02

    def features(self, observation):

        if self.direct:

            x = observation.astype(float)

        else:

            data = self.encoder.encode(
                observation
            )

            # Actual spike-driven membrane
            # response at 20 ms.

            k = int(
                round(20.0 / self.encoder.dt)
            ) - 1

            x = data["voltage"][k].copy()

        norm = np.linalg.norm(x)

        if norm > 1e-12:
            x /= norm

        return x

    def act(self, observation):

        x = self.features(observation)

        logits = (
            self.W @ x
        ) / self.temperature

        logits -= logits.max()

        p = np.exp(logits)
        p /= p.sum()

        # One stochastic action spike
        action = int(
            self.rng.choice(4, p=p)
        )

        spike = np.zeros(4)
        spike[action] = 1.0

        eligibility = (
            np.outer(spike - p, x)
            / self.temperature
        )

        return action, eligibility, p

    def learn(self, eligibility, reward):

        advantage = reward - self.baseline

        self.W = np.clip(
            self.W
            + self.eta * advantage * eligibility,
            0.0,
            0.6
        )

        self.baseline += (
            self.baseline_alpha
            * advantage
        )


def lifetime(mode, brain_seed,
             world_seed, encoder):

    world = EdenLife(
        seed=world_seed,
        max_age=MAX_AGE
    )

    individual_seed = (
        brain_seed * 100000 + world_seed
    )

    adam = LifetimeADAM(
        seed=individual_seed,
        encoder=encoder,
        direct=(mode == "direct_adaptive")
    )

    random_rng = np.random.default_rng(
        individual_seed + 1000
    )

    observation = world.observe()

    energies = [world.energy]
    actions = []
    rewards = []
    food_history = [0]
    entropy_history = []

    action_counts = np.zeros(4, dtype=int)

    while not world.done:

        if mode == "random_agent":

            action = int(
                random_rng.integers(4)
            )

            eligibility = None
            probabilities = np.full(4, 0.25)

        else:

            action, eligibility, probabilities = (
                adam.act(observation)
            )

        action_counts[action] += 1

        observation, reward, done = (
            world.step(action)
        )

        if mode in (
            "neural_adaptive",
            "direct_adaptive",
            "neural_random_reward"
        ):

            learning_reward = reward

            if mode == "neural_random_reward":

                # Feedback independent of actions
                learning_reward = float(
                    random_rng.choice([
                        -1.0 / 12.0,
                        11.0 / 12.0
                    ], p=[0.9, 0.1])
                )

            adam.learn(
                eligibility,
                learning_reward
            )

        energies.append(world.energy)
        actions.append(action)
        rewards.append(reward)
        food_history.append(world.food_eaten)

        entropy = -np.sum(
            probabilities
            * np.log(probabilities + 1e-12)
        )

        entropy_history.append(entropy)

    change = np.linalg.norm(
        adam.W - adam.initial_weights
    )

    return {
        "age": world.age,
        "survived": world.alive,
        "food": world.food_eaten,
        "collisions": world.collisions,
        "final_energy": world.energy,
        "weight_change": change,
        "action_counts": action_counts,
        "entropy": np.mean(entropy_history),
        "energies": np.array(energies),
        "actions": np.array(actions),
        "rewards": np.array(rewards),
        "food_history": np.array(food_history),
        "weights": adam.W.copy()
    }


start = time.perf_counter()

summary = []
all_lifetimes = {
    mode: [] for mode in MODES
}

# Reuse deterministic frozen encoders.
# This saves substantial computation.
encoders = {
    seed: RewardADAM(seed=seed)
    for seed in SEEDS
}

for mode in MODES:

    print(f"\n=== {mode.upper()} ===")

    for seed in SEEDS:

        results = []

        for world_seed in WORLD_SEEDS:

            result = lifetime(
                mode,
                seed,
                world_seed,
                encoders[seed]
            )

            results.append(result)

            all_lifetimes[mode].append(
                result["age"]
            )

            summary.append([
                mode,
                seed,
                world_seed,
                result["age"],
                int(result["survived"]),
                result["food"],
                result["collisions"],
                result["final_energy"],
                result["weight_change"],
                result["entropy"],
                *result["action_counts"]
            ])

            # Save one preselected lifetime
            # per configuration and seed.
            if world_seed == WORLD_SEEDS[0]:

                np.savez_compressed(
                    RESULTS / (
                        f"{mode}_{seed}_lifetime.npz"
                    ),
                    energies=result["energies"],
                    actions=result["actions"],
                    rewards=result["rewards"],
                    food_history=result["food_history"],
                    weights=result["weights"]
                )

        print(
            f"Seed {seed} | "
            f"Mean age: "
            f"{np.mean([r['age'] for r in results]):.2f} | "
            f"Survival: "
            f"{np.mean([r['survived'] for r in results]):.2%} | "
            f"Food: "
            f"{np.mean([r['food'] for r in results]):.2f} | "
            f"Collisions: "
            f"{np.mean([r['collisions'] for r in results]):.2f}"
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
        "food_eaten",
        "collisions",
        "final_energy",
        "weight_change",
        "mean_action_entropy",
        "north_count",
        "east_count",
        "south_count",
        "west_count"
    ])

    writer.writerows(summary)


print("\n=== AGGREGATE RESULTS ===")

for mode in MODES:

    rows = np.array([
        row[3:]
        for row in summary
        if row[0] == mode
    ], dtype=float)

    print(f"\n{mode}")

    print("Mean age:", rows[:, 0].mean())
    print("Median age:", np.median(rows[:, 0]))
    print("Age std:", rows[:, 0].std())

    print(
        "Survived limit:",
        rows[:, 1].mean()
    )

    print("Mean food:", rows[:, 2].mean())

    print(
        "Food per 100 steps:",
        100 * rows[:, 2].sum()
        / rows[:, 0].sum()
    )

    print(
        "Collisions per 100 steps:",
        100 * rows[:, 3].sum()
        / rows[:, 0].sum()
    )

    print(
        "Weight change:",
        rows[:, 5].mean()
    )

    print(
        "Action entropy:",
        rows[:, 6].mean()
    )

    action_totals = rows[:, 7:11].sum(axis=0)

    print(
        "Action distribution:",
        action_totals / action_totals.sum()
    )


# Survival curves
plt.figure(figsize=(10, 6))

ages = np.arange(MAX_AGE + 1)

for mode in MODES:

    lifetimes = np.array(
        all_lifetimes[mode]
    )

    survival = [
        np.mean(lifetimes >= age)
        for age in ages
    ]

    plt.plot(
        ages,
        survival,
        label=mode
    )

plt.xlabel("Lifetime step")
plt.ylabel("Fraction reaching age")
plt.title("EDEN-0002 — Lifetime survival")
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

print("EDEN-0002 completed.")