
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.refractory import (
    RefractoryLIFNetwork
)
from src.synapses.trace_stdp import TraceSTDP

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

N = 11
DT = 0.1
EPOCHS = 27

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

LABELS = ["vertical", "horizontal"]

# Sensory neurons: 0-8
# Response neurons: 9-10

MASK = np.zeros((N, N), dtype=bool)
MASK[9:11, 0:9] = True

W_INITIAL = np.zeros((N, N))
W_INITIAL[MASK] = 0.02


def encode(pattern):

    spikes = np.zeros(N, dtype=int)
    spikes[:9] = pattern

    return spikes


def train(learning=True, delay=10.0, swap=False):

    plasticity = TraceSTDP(
        W_INITIAL,
        MASK
    )

    history = [plasticity.W.copy()]

    for epoch in range(EPOCHS):

        for label, pattern in enumerate(PATTERNS):

            sensory = encode(pattern)

            plasticity.update(
                sensory,
                dt=500.0,
                learning=learning
            )

            # Teacher stimulates correct response
            response = np.zeros(N, dtype=int)

            output = 1 - label if swap else label
            response[9 + output] = 1

            plasticity.update(
                response,
                dt=delay,
                learning=learning
            )

        history.append(plasticity.W.copy())

    plasticity.reset_traces()

    return plasticity.W.copy(), np.array(history)


def probe(weights, pattern):

    net = RefractoryLIFNetwork(
        weights,
        refractory_ms=5.0
    )

    net.S = encode(pattern)

    net.J += net.W @ net.S

    net.V[net.S == 1] = net.v_reset
    net.remaining[net.S == 1] = 5.0

    external = np.zeros(N)

    first_spike = np.full(2, np.inf)
    counts = np.zeros(2, dtype=int)

    for k in range(round(100 / DT)):

        _, s, _ = net.step(external, DT)

        t = (k + 1) * DT

        output = s[9:11]

        counts += output

        newly_fired = (
            (output == 1)
            & np.isinf(first_spike)
        )

        first_spike[newly_fired] = t

    # Decode first-spike latency
    if first_spike[0] == first_spike[1]:

        prediction = -1

    else:

        prediction = int(np.argmin(first_spike))

    return prediction, first_spike, counts


# Build testing dataset
def make_tests(swap=False):

    tests = []

    for label, pattern in enumerate(PATTERNS):

        expected = 1 - label if swap else label

        # Clean training pattern
        tests.append((
            f"{LABELS[label]}_clean",
            pattern.copy(),
            expected,
            "clean"
        ))

        # Every possible single-pixel corruption
        for pixel in range(9):

            noisy = pattern.copy()
            noisy[pixel] = 1 - noisy[pixel]

            tests.append((
                f"{LABELS[label]}_flip_{pixel}",
                noisy,
                expected,
                "unseen"
            ))

    # Rejection tests
    tests.append((
        "blank",
        np.zeros(9, dtype=int),
        -1,
        "rejection"
    ))

    tests.append((
        "ambiguous_cross",
        np.maximum(VERTICAL, HORIZONTAL),
        -1,
        "rejection"
    ))

    tests.append((
        "center_only",
        np.array([
            0, 0, 0,
            0, 1, 0,
            0, 0, 0
        ]),
        -1,
        "rejection"
    ))

    return tests


def label_name(index):

    if index == -1:
        return "undecided"

    return LABELS[index]


summary = []


def run(name, learning=True, delay=10.0, swap=False):

    W, history = train(
        learning=learning,
        delay=delay,
        swap=swap
    )

    tests = make_tests(swap=swap)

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

    print(f"\n{name}")
    print("Learned sensory weights:")
    print(np.round(W[9:11, :9], 5))

    for test, pattern, expected, category in tests:

        predicted, latency, counts = probe(
            W, pattern
        )

        success = predicted == expected

        correct[category] += int(success)
        totals[category] += 1

        rows.append([
            test,
            category,
            label_name(expected),
            label_name(predicted),
            latency[0],
            latency[1],
            counts[0],
            counts[1],
            bool(success)
        ])

        if not success:

            print(
                f"Incorrect: {test} | "
                f"Expected: {label_name(expected)} | "
                f"Got: {label_name(predicted)}"
            )

    scores = []

    for category in correct:

        accuracy = (
            correct[category] / totals[category]
        )

        scores.append(accuracy)

        print(
            f"{category}: "
            f"{correct[category]}/{totals[category]} "
            f"({accuracy:.2%})"
        )

    overall = (
        sum(correct.values())
        / sum(totals.values())
    )

    print(f"Overall accuracy: {overall:.2%}")

    summary.append([
        name,
        *scores,
        overall
    ])

    np.savez_compressed(
        RESULTS / f"{name}.npz",
        initial_weights=W_INITIAL,
        final_weights=W,
        weight_history=history
    )

    with open(
        RESULTS / f"{name}_predictions.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "test",
            "category",
            "expected",
            "predicted",
            "vertical_latency_ms",
            "horizontal_latency_ms",
            "vertical_spikes",
            "horizontal_spikes",
            "correct"
        ])

        writer.writerows(rows)

    # Visualize learned receptive fields
    fig, axes = plt.subplots(
        1, 2, figsize=(8, 4)
    )

    for i in range(2):

        field = W[9 + i, :9].reshape(3, 3)

        image = axes[i].imshow(
            field,
            cmap="viridis",
            vmin=0,
            vmax=0.4
        )

        axes[i].set_title(LABELS[i])

        for r in range(3):
            for c in range(3):

                axes[i].text(
                    c, r,
                    f"{field[r, c]:.3f}",
                    ha="center",
                    va="center",
                    color="white"
                )

        axes[i].set_xticks([])
        axes[i].set_yticks([])

    fig.colorbar(
        image,
        ax=axes,
        label="Synaptic weight (nA)"
    )

    fig.suptitle(f"GEN-0010 | {name}")

    fig.savefig(
        RESULTS / f"{name}_fields.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


run("trained")
run("fixed_control", learning=False)
run("delayed_training", delay=100.0)
run("swapped_training", swap=True)


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "clean_accuracy",
        "unseen_accuracy",
        "rejection_accuracy",
        "overall_accuracy"
    ])

    writer.writerows(summary)

print("\nGEN-0010 completed.")
