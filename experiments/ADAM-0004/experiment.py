
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.adam_reward import RewardADAM

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

SEEDS = [42, 43, 44]
EPOCHS = 400

VERTICAL = np.array([
    0, 1, 0,
    0, 1, 0,
    0, 1, 0
])

HORIZONTAL = np.array([
    0, 0, 0,
    1, 1, 1,
    0, 0, 0
])

BLANK = np.zeros(9, dtype=int)

TRAIN = [
    (VERTICAL, 0),
    (HORIZONTAL, 1),
    (BLANK, 2)
]


def make_tests():

    tests = []

    for label, pattern in enumerate(
        [VERTICAL, HORIZONTAL]
    ):

        tests.append((
            pattern.copy(), label, "clean"
        ))

        for pixel in range(9):

            noisy = pattern.copy()
            noisy[pixel] = 1 - noisy[pixel]

            tests.append((
                noisy, label, "unseen"
            ))

    tests.extend([
        (BLANK, 2, "rejection"),
        (
            np.maximum(VERTICAL, HORIZONTAL),
            2, "rejection"
        ),
        (
            np.array([
                0, 0, 0,
                0, 1, 0,
                0, 0, 0
            ]),
            2, "rejection"
        )
    ])

    return tests


TESTS = make_tests()


def evaluate(adam):

    correct = {
        "clean": 0,
        "unseen": 0,
        "rejection": 0
    }

    totals = dict.fromkeys(correct, 0)

    confusion = np.zeros(
        (3, 3), dtype=int
    )

    rows = []

    for pattern, expected, category in TESTS:

        result = adam.act(
            pattern, explore=False
        )

        action = result["action"]
        success = action == expected

        correct[category] += int(success)
        totals[category] += 1

        confusion[expected, action] += 1

        rows.append([
            "".join(map(str, pattern)),
            category,
            expected,
            action,
            *result["latencies"],
            result["decision_spiked"],
            success
        ])

    scores = {
        k: correct[k] / totals[k]
        for k in correct
    }

    scores["overall"] = (
        sum(correct.values())
        / sum(totals.values())
    )

    # Average recall across all three actions
    scores["balanced"] = float(
        np.mean(
            np.diag(confusion)
            / confusion.sum(axis=1)
        )
    )

    return scores, confusion, rows


def run(
    condition,
    seed,
    learning=True,
    random_reward=False
):

    adam = RewardADAM(seed=seed)

    order_rng = np.random.default_rng(
        seed + 1000
    )

    reward_rng = np.random.default_rng(
        seed + 2000
    )

    name = f"{condition}_seed_{seed}"

    before, _, _ = evaluate(adam)

    reward_history = []
    weight_history = []
    training_spike_fraction = []

    print(f"\n=== {name.upper()} ===")

    for epoch in range(EPOCHS):

        rewards = []
        decisions_spiked = []

        # Gradually reduce exploration noise
        progress = epoch / (EPOCHS - 1)

        noise = 0.08 * (1 - progress) + 0.02

        for index in order_rng.permutation(
            len(TRAIN)
        ):

            pattern, expected = TRAIN[index]

            result = adam.act(
                pattern,
                explore=True,
                noise_std=noise
            )

            action = result["action"]

            actual_reward = float(
                action == expected
            )

            # Environment provides feedback
            if random_reward:

                reward = float(
                    reward_rng.random() < 1 / 3
                )

            else:

                reward = actual_reward

            if learning:

                adam.learn(
                    result["eligibility"],
                    reward
                )

            rewards.append(actual_reward)

            decisions_spiked.append(
                result["decision_spiked"]
            )

        reward_history.append(
            np.mean(rewards)
        )

        training_spike_fraction.append(
            np.mean(decisions_spiked)
        )

        weight_history.append(
            adam.W.copy()
        )

        if (epoch + 1) % 100 == 0:

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Recent success: "
                f"{np.mean(reward_history[-50:]):.2%}"
            )

    after, confusion, rows = evaluate(adam)

    print("Before:", before)
    print("After: ", after)

    print("Confusion matrix:")
    print(confusion)

    print("Clean action latencies:")

    for pattern, expected in TRAIN:

        result = adam.act(pattern)

        print(
            f"Expected: {expected} | "
            f"Action: {result['action']} | "
            f"Latencies: {result['latencies']} | "
            f"Spiked: {result['decision_spiked']}"
        )

    change = np.linalg.norm(
        adam.W - adam.initial_weights
    )

    print("Weight change:", change)

    print(
        "Saturated action weights:",
        np.sum(
            np.isclose(adam.W, 0.0)
            | np.isclose(adam.W, 0.6)
        )
    )

    adam.save(
        RESULTS / f"{name}_checkpoint.npz"
    )

    np.savez_compressed(
        RESULTS / f"{name}_history.npz",
        reward_history=reward_history,
        weight_history=weight_history,
        confusion=confusion,
        spike_fraction=training_spike_fraction
    )

    with open(
        RESULTS / f"{name}_predictions.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "pattern",
            "category",
            "expected",
            "action",
            "latency_0",
            "latency_1",
            "latency_2",
            "decision_spiked",
            "correct"
        ])

        writer.writerows(rows)

    return [
        condition,
        seed,
        before["overall"],
        after["clean"],
        after["unseen"],
        after["rejection"],
        after["overall"],
        after["balanced"],
        np.mean(reward_history[-50:]),
        change
    ], reward_history


summary = []
histories = {}

conditions = [
    ("reward_learning", True, False),
    ("random_reward", True, True),
    ("frozen_control", False, False)
]

for condition, learning, random_reward in conditions:

    histories[condition] = []

    for seed in SEEDS:

        row, history = run(
            condition,
            seed,
            learning=learning,
            random_reward=random_reward
        )

        summary.append(row)

        histories[condition].append(history)


with open(
    RESULTS / "summary.csv",
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "seed",
        "before_accuracy",
        "clean_accuracy",
        "unseen_accuracy",
        "rejection_accuracy",
        "overall_accuracy",
        "balanced_accuracy",
        "recent_training_success",
        "weight_change"
    ])

    writer.writerows(summary)


# Aggregate learning curves
plt.figure(figsize=(10, 6))

window = 25

for condition, runs in histories.items():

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

    epochs = np.arange(
        window, EPOCHS + 1
    )

    plt.plot(
        epochs, mean, label=condition
    )

    plt.fill_between(
        epochs,
        np.clip(mean - std, 0, 1),
        np.clip(mean + std, 0, 1),
        alpha=0.15
    )

plt.axhline(
    1 / 3,
    linestyle="--",
    label="Uniform random baseline"
)

plt.xlabel("Epoch")
plt.ylabel("Action success")
plt.title("ADAM-0004 — Reward learning")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "learning_comparison.png",
    dpi=150
)

plt.close()


print("\n=== AGGREGATE RESULTS ===")

for condition, _, _ in conditions:

    values = np.array([
        row[2:]
        for row in summary
        if row[0] == condition
    ], dtype=float)

    print(f"\n{condition}")

    for index, metric in enumerate([
        "Before accuracy",
        "Clean accuracy",
        "Unseen accuracy",
        "Rejection accuracy",
        "Overall accuracy",
        "Balanced accuracy",
        "Training success",
        "Weight change"
    ]):

        print(
            f"{metric}: "
            f"{values[:, index].mean():.4f} "
            f"+/- {values[:, index].std():.4f}"
        )

print("\nADAM-0004 completed.")
