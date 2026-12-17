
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

EPOCHS = 40
SEED = 42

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

PATTERNS = [VERTICAL, HORIZONTAL]


def make_tests():

    tests = []

    for label, pattern in enumerate(PATTERNS):

        tests.append((
            pattern.copy(), label, "clean"
        ))

        # Previously unseen patterns
        for pixel in range(9):

            noisy = pattern.copy()
            noisy[pixel] = 1 - noisy[pixel]

            tests.append((
                noisy, label, "unseen"
            ))

    # Rejection tests
    tests.append((
        np.zeros(9, dtype=int),
        -1,
        "rejection"
    ))

    tests.append((
        np.maximum(VERTICAL, HORIZONTAL),
        -1,
        "rejection"
    ))

    tests.append((
        np.array([0, 0, 0, 0, 1, 0, 0, 0, 0]),
        -1,
        "rejection"
    ))

    return tests


TESTS = make_tests()


def evaluate(adam):

    correct = {
        "clean": 0,
        "unseen": 0,
        "rejection": 0
    }

    totals = {
        "clean": 0,
        "unseen": 0,
        "rejection": 0
    }

    rows = []

    W_before = adam.plasticity.W.copy()
    theta_before = adam.thresholds.copy()

    for pattern, expected, category in TESTS:

        result = adam.experience(
            pattern,
            teacher=None,
            learning=False,
            homeostasis=False
        )

        prediction = result["prediction"]

        success = prediction == expected

        totals[category] += 1
        correct[category] += int(success)

        rows.append([
            "".join(map(str, pattern)),
            category,
            expected,
            prediction,
            result["latencies"][0],
            result["latencies"][1],
            result["mean_core_rate"],
            success
        ])

    # Confirm evaluation cannot modify memories
    assert np.array_equal(
        W_before, adam.plasticity.W
    )

    assert np.array_equal(
        theta_before, adam.thresholds
    )

    scores = {
        key: correct[key] / totals[key]
        for key in correct
    }

    scores["overall"] = (
        sum(correct.values())
        / sum(totals.values())
    )

    return scores, rows


def run(
    name,
    plasticity=True,
    homeostasis=True,
    recurrent=True
):

    adam = ADAM(
        seed=SEED,
        recurrent=recurrent
    )

    rng = np.random.default_rng(SEED)

    before, _ = evaluate(adam)

    training_rates = []
    weight_changes = []
    threshold_history = []

    print(f"\n=== {name.upper()} ===")

    for epoch in range(EPOCHS):

        epoch_rates = []

        for trial, label in enumerate(
            rng.permutation(2)
        ):

            result = adam.experience(
                PATTERNS[label],
                teacher=int(label),
                learning=plasticity,
                homeostasis=homeostasis,
                spark=(epoch == 0 and trial == 0)
            )

            epoch_rates.append(
                result["mean_core_rate"]
            )

        training_rates.append(
            np.mean(epoch_rates)
        )

        threshold_history.append(
            adam.thresholds.copy()
        )

        change = np.linalg.norm(
            adam.W - adam.initial_weights
        )

        weight_changes.append(change)

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Core rate: "
                f"{training_rates[-1]:7.2f} Hz | "
                f"Weight change: {change:.5f}"
            )

    after, predictions = evaluate(adam)

    print("Before:", before)
    print("After: ", after)

    print(
        "Final mean core threshold:",
        np.mean(adam.thresholds[adam.core])
    )

    print(
        "Final weight change:",
        weight_changes[-1]
    )

    print(
        "Final training core rate:",
        training_rates[-1]
    )

    # Save learned parameters
    adam.save(
        RESULTS / f"{name}_checkpoint.npz"
    )

    # Save testing results
    with open(
        RESULTS / f"{name}_predictions.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "pattern",
            "category",
            "expected",
            "prediction",
            "latency_0_ms",
            "latency_1_ms",
            "mean_core_rate_Hz",
            "correct"
        ])

        writer.writerows(predictions)

    np.savez_compressed(
        RESULTS / f"{name}_history.npz",
        initial_weights=adam.initial_weights,
        final_weights=adam.W,
        training_rates=training_rates,
        weight_changes=weight_changes,
        threshold_history=threshold_history
    )

    # Neural activity during unassisted recall
    probe = adam.experience(
        VERTICAL,
        teacher=None,
        learning=False,
        homeostasis=False
    )

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9)
    )

    axes[0, 0].imshow(
        adam.W,
        cmap="coolwarm",
        vmin=-0.8,
        vmax=0.8
    )

    axes[0, 0].set_title("Learned connectivity")
    axes[0, 0].set_xlabel("Presynaptic neuron")
    axes[0, 0].set_ylabel("Postsynaptic neuron")

    axes[0, 1].plot(training_rates)
    axes[0, 1].axhline(
        adam.target_rate,
        linestyle="--"
    )

    axes[0, 1].set_title("Core activity")
    axes[0, 1].set_ylabel("Rate (Hz)")
    axes[0, 1].set_xlabel("Epoch")

    axes[1, 0].plot(weight_changes)
    axes[1, 0].set_title("Synaptic adaptation")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Weight change norm")

    spike_times = [
        np.flatnonzero(
            probe["spikes"][:, i]
        ) * adam.dt
        for i in range(adam.n)
    ]

    axes[1, 1].eventplot(
        spike_times,
        linelengths=0.8
    )

    axes[1, 1].set_title("Unassisted recall")
    axes[1, 1].set_xlabel("Time (ms)")
    axes[1, 1].set_ylabel("Neuron")

    fig.suptitle(f"ADAM v0.1 | {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)

    return [
        name,
        before["overall"],
        after["clean"],
        after["unseen"],
        after["rejection"],
        after["overall"],
        training_rates[-1],
        weight_changes[-1]
    ]


summary = []

summary.append(run("full_adam"))

summary.append(
    run("no_plasticity", plasticity=False)
)

summary.append(
    run("no_homeostasis", homeostasis=False)
)

summary.append(
    run("no_recurrence", recurrent=False)
)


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
        "final_core_rate_Hz",
        "weight_change_norm"
    ])

    writer.writerows(summary)

print("\nADAM-0001 completed.")
print("Checkpoints and results:", RESULTS)
