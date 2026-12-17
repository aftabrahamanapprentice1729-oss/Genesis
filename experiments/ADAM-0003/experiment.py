
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.adam import ADAM

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

CHECKPOINT = (
    ROOT / "experiments/ADAM-0001B/results"
    / "full_adam_checkpoint.npz"
)

SEED = 42
EPOCHS = 300
ETA = 0.1
BASELINE = 1 / 3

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

# Actions:
# 0 = vertical
# 1 = horizontal
# 2 = abstain

TRAIN = [
    (VERTICAL, 0),
    (HORIZONTAL, 1),
    (BLANK, 2)
]


def features(adam, pattern, temporal=True):

    result = adam.experience(
        pattern,
        teacher=None,
        learning=False,
        homeostasis=False
    )

    spikes = result["spikes"][1:, adam.core]

    if temporal:

        bin_steps = round(10 / adam.dt)

        x = spikes.reshape(
            -1, bin_steps, len(adam.core)
        ).sum(axis=1).ravel()

    else:

        x = spikes.sum(axis=0)

    x = x.astype(float)

    norm = np.linalg.norm(x)

    if norm > 0:
        x /= norm

    # Add bias feature
    return np.append(x, 1.0)


class RewardPolicy:

    def __init__(self, n_features, rng):

        self.U = np.zeros((3, n_features))
        self.rng = rng

    def probabilities(self, x):

        z = self.U @ x

        # Numerically stable softmax
        z -= np.max(z)

        p = np.exp(z)

        return p / p.sum()

    def act(self, x):

        p = self.probabilities(x)

        action = self.rng.choice(
            3, p=p
        )

        return action, p

    def predict(self, x):

        p = self.probabilities(x)

        winners = np.flatnonzero(
            np.isclose(p, p.max())
        )

        if len(winners) != 1:
            return 2

        return int(winners[0])

    def learn(self, x, action, p, reward):

        direction = -p.copy()
        direction[action] += 1

        advantage = reward - BASELINE

        self.U += (
            ETA * advantage
            * np.outer(direction, x)
        )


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


def evaluate(policy, tests):

    correct = {
        "clean": 0,
        "unseen": 0,
        "rejection": 0
    }

    totals = dict.fromkeys(correct, 0)

    for x, label, category in tests:

        action = policy.predict(x)

        correct[category] += int(
            action == label
        )

        totals[category] += 1

    scores = {
        k: correct[k] / totals[k]
        for k in correct
    }

    scores["overall"] = (
        sum(correct.values())
        / sum(totals.values())
    )

    return scores


def run(
    name,
    trained=True,
    temporal=True,
    random_reward=False,
    learning=True
):

    rng = np.random.default_rng(SEED)

    adam = ADAM(seed=SEED)

    if trained:
        adam.load(CHECKPOINT)

    # Cache deterministic frozen-core responses.
    train_data = [
        (features(adam, p, temporal), y)
        for p, y in TRAIN
    ]

    test_data = [
        (features(adam, p, temporal), y, c)
        for p, y, c in TESTS
    ]

    policy = RewardPolicy(
        len(train_data[0][0]),
        rng
    )

    before = evaluate(policy, test_data)

    reward_history = []

    print(f"\n=== {name.upper()} ===")

    for epoch in range(EPOCHS):

        rewards = []

        for index in rng.permutation(
            len(train_data)
        ):

            x, correct_action = train_data[index]

            action, p = policy.act(x)

            # Environment evaluates the action.
            actual_reward = float(
                action == correct_action
            )

            if random_reward:

                reward = float(
                    rng.random() < 1 / 3
                )

            else:

                reward = actual_reward

            # Policy receives reward, not label.
            if learning:
                policy.learn(
                    x, action, p, reward
                )

            rewards.append(actual_reward)

        reward_history.append(
            np.mean(rewards)
        )

        if (epoch + 1) % 50 == 0:

            recent = np.mean(
                reward_history[-50:]
            )

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Recent success: {recent:.2%}"
            )

    after = evaluate(policy, test_data)

    print("Before:", before)
    print("After: ", after)

    print("Learned action probabilities:")

    for (x, label), label_name in zip(
        train_data,
        ["Vertical", "Horizontal", "Blank"]
    ):

        print(
            label_name,
            np.round(
                policy.probabilities(x), 4
            )
        )

    np.savez_compressed(
        RESULTS / f"{name}.npz",
        decision_weights=policy.U,
        reward_history=reward_history
    )

    plt.figure(figsize=(9, 5))

    window = 20

    smoothed = np.convolve(
        reward_history,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        np.arange(window, EPOCHS + 1),
        smoothed
    )

    plt.axhline(
        1 / 3,
        linestyle="--",
        label="Uniform random baseline"
    )

    plt.ylim(0, 1.05)
    plt.xlabel("Epoch")
    plt.ylabel("Actual action success")
    plt.title(name)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close()

    return [
        name,
        before["overall"],
        after["clean"],
        after["unseen"],
        after["rejection"],
        after["overall"],
        np.mean(reward_history[-50:])
    ]


summary = [
    run("trained_temporal"),
    run("trained_rate", temporal=False),
    run("untrained_temporal", trained=False),
    run("random_reward", random_reward=True),
    run("frozen_control", learning=False)
]


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "before_accuracy",
        "clean_accuracy",
        "unseen_accuracy",
        "rejection_accuracy",
        "overall_accuracy",
        "recent_training_success"
    ])

    writer.writerows(summary)

print("\nADAM-0003 completed.")
