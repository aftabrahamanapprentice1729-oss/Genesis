
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.environment.eden import Eden
from src.networks.adam_eden_active import (
    ActiveEdenADAM as EdenADAM
)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]

EPISODES = 300
TEST_EPISODES = 60

# Different seeds for training and evaluation
TRAIN_MAPS = np.arange(
    10000, 10000 + EPISODES
)

TEST_MAPS = np.arange(
    90000, 90000 + TEST_EPISODES
)


def episode(
    adam,
    map_seed,
    mode,
    training,
    rng,
    reward_rng,
    noise=0.06
):

    world = Eden(max_steps=30)

    observation = world.reset(
        int(map_seed)
    )

    total_reward = 0.0

    collisions = 0
    stationary = 0

    while not world.done:

        if mode == "random_agent":

            action = int(rng.integers(4))
            eligibility = None

        else:

            result = adam.act(
                observation,
                explore=training,
                noise_std=noise
            )

            action = result["action"]

            eligibility = result["eligibility"]

        observation, reward, done = world.step(
            action
        )

        if training and mode in (
            "reward_learning",
            "random_reward"
        ):

            learning_reward = reward

            if mode == "random_reward":

                learning_reward = float(
                    reward_rng.choice(
                        [-0.2, 0.2]
                    )
                )

            adam.learn(
                eligibility,
                learning_reward
            )

        total_reward += reward

        collisions += int(reward == -0.5)
        stationary += int(action == -1)

    return {
        "success": world.success,
        "steps": world.steps,
        "reward": total_reward,
        "collisions": collisions,
        "stationary": stationary,
        "world": world
    }


def evaluate(adam, mode, seed):

    rng = np.random.default_rng(seed + 5000)
    reward_rng = np.random.default_rng(seed + 6000)

    results = []

    for map_seed in TEST_MAPS:

        result = episode(
            adam,
            map_seed,
            mode,
            training=False,
            rng=rng,
            reward_rng=reward_rng
        )

        results.append(result)

    successful_steps = [
        r["steps"]
        for r in results
        if r["success"]
    ]

    metrics = {
        "success": np.mean([
            r["success"] for r in results
        ]),
        "reward": np.mean([
            r["reward"] for r in results
        ]),
        "steps": np.mean([
            r["steps"] for r in results
        ]),
        "successful_steps": (
            np.mean(successful_steps)
            if successful_steps
            else np.nan
        ),
        "collisions": np.mean([
            r["collisions"] for r in results
        ]),
        "stationary": np.mean([
            r["stationary"] for r in results
        ])
    }

    return metrics, results


def plot_world(world, path):

    grid = np.zeros((7, 7))

    for r, c in world.walls:
        grid[r, c] = 1

    grid[world.hazard] = 2
    grid[world.food] = 3

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(
        grid,
        cmap="viridis",
        vmin=0,
        vmax=3
    )

    trajectory = np.array(
        world.trajectory
    )

    ax.plot(
        trajectory[:, 1],
        trajectory[:, 0],
        "w-o",
        markersize=4,
        linewidth=2
    )

    sr, sc = world.trajectory[0]

    ax.text(
        sc, sr, "A",
        color="red",
        fontweight="bold",
        ha="center"
    )

    fr, fc = world.food

    ax.text(
        fc, fr, "FOOD",
        color="black",
        fontweight="bold",
        ha="center",
        fontsize=8
    )

    hr, hc = world.hazard

    ax.text(
        hc, hr, "!",
        color="red",
        fontweight="bold",
        ha="center"
    )

    ax.set_title(
        f"Success: {world.success} | "
        f"Steps: {world.steps}"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=150)

    plt.close(fig)


def run(mode, seed):

    adam = EdenADAM(seed=seed)

    rng = np.random.default_rng(seed + 1000)
    reward_rng = np.random.default_rng(seed + 2000)

    name = f"{mode}_seed_{seed}"

    before, _ = evaluate(adam, mode, seed)

    history = []
    rewards = []

    print(f"\n=== {name.upper()} ===")

    for ep, map_seed in enumerate(TRAIN_MAPS):

        progress = ep / (EPISODES - 1)

        noise = (
            0.08 * (1 - progress)
            + 0.02
        )

        result = episode(
            adam,
            map_seed,
            mode,
            training=True,
            rng=rng,
            reward_rng=reward_rng,
            noise=noise
        )

        history.append(
            float(result["success"])
        )

        rewards.append(
            result["reward"]
        )

        if (ep + 1) % 50 == 0:

            print(
                f"Episode {ep + 1:3d} | "
                f"Success: "
                f"{np.mean(history[-50:]):.2%} | "
                f"Mean reward: "
                f"{np.mean(rewards[-50:]):.3f}"
            )

    after, test_results = evaluate(
        adam, mode, seed
    )

    print("Before:", before)
    print("After: ", after)

    weight_change = np.linalg.norm(
        adam.W - adam.initial_weights
    )

    print("Weight change:", weight_change)

    print(
        "Saturated synapses:",
        np.sum(
            np.isclose(adam.W, 0)
            | np.isclose(adam.W, 0.6)
        )
    )

    adam.save(
        RESULTS / f"{name}_checkpoint.npz"
    )

    np.savez_compressed(
        RESULTS / f"{name}_history.npz",
        success_history=history,
        reward_history=rewards,
        initial_weights=adam.initial_weights,
        final_weights=adam.W
    )

    # Save complete test performance
    with open(
        RESULTS / f"{name}_tests.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "map_seed",
            "success",
            "steps",
            "reward",
            "collisions",
            "stationary",
            "trajectory"
        ])

        for map_seed, result in zip(
            TEST_MAPS, test_results
        ):

            writer.writerow([
                map_seed,
                result["success"],
                result["steps"],
                result["reward"],
                result["collisions"],
                result["stationary"],
                result["world"].trajectory
            ])

    # Fixed examples, avoiding cherry-picking
    for i in range(3):

        plot_world(
            test_results[i]["world"],
            RESULTS / f"{name}_map_{i}.png"
        )

    return [
        mode,
        seed,
        before["success"],
        np.mean(history[-50:]),
        after["success"],
        after["reward"],
        after["steps"],
        after["successful_steps"],
        after["collisions"],
        after["stationary"],
        weight_change
    ], history


MODES = [
    "reward_learning",
    "random_reward",
    "frozen_control",
    "random_agent"
]

summary = []
histories = {}

for mode in MODES:

    histories[mode] = []

    for seed in SEEDS:

        row, history = run(mode, seed)

        summary.append(row)
        histories[mode].append(history)


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "seed",
        "before_success",
        "recent_training_success",
        "unseen_success",
        "mean_reward",
        "mean_steps",
        "successful_steps",
        "mean_collisions",
        "mean_stationary",
        "weight_change"
    ])

    writer.writerows(summary)


# Aggregate training performance
plt.figure(figsize=(10, 6))

window = 25

for mode, runs in histories.items():

    smoothed = np.array([
        np.convolve(
            history,
            np.ones(window) / window,
            mode="valid"
        )
        for history in runs
    ])

    mean = smoothed.mean(axis=0)
    std = smoothed.std(axis=0)

    x = np.arange(window, EPISODES + 1)

    plt.plot(x, mean, label=mode)

    plt.fill_between(
        x,
        np.clip(mean - std, 0, 1),
        np.clip(mean + std, 0, 1),
        alpha=0.12
    )

plt.xlabel("Episode")
plt.ylabel("Food acquisition success")
plt.ylim(0, 1.05)
plt.title("EDEN-0001 — Environmental Learning")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "learning_curves.png",
    dpi=150
)

plt.close()


print("\n=== AGGREGATE RESULTS ===")

for mode in MODES:

    rows = np.array([
        r[2:]
        for r in summary
        if r[0] == mode
    ], dtype=float)

    print(f"\n{mode}")

    for i, metric in enumerate([
        "Before success",
        "Training success",
        "Unseen success",
        "Mean reward",
        "Mean steps",
        "Successful steps",
        "Collisions",
        "Stationary",
        "Weight change"
    ]):

        valid = rows[:, i][
            np.isfinite(rows[:, i])
        ]

        if len(valid):

            print(
                f"{metric}: "
                f"{valid.mean():.4f} "
                f"+/- {valid.std():.4f}"
            )

        else:

            print(f"{metric}: N/A")


print("\nEDEN-0001 completed.")
