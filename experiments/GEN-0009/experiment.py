
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.synapses.trace_stdp import TraceSTDP
from src.networks.refractory import RefractoryLIFNetwork

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

N = 4
DT = 0.1
LABELS = ["A", "B", "X", "Y"]

A, B, X, Y = range(N)

# Four possible sensory-response connections
MASK = np.zeros((N, N), dtype=bool)
MASK[2:4, 0:2] = True

W_INITIAL = np.zeros((N, N))
W_INITIAL[MASK] = 0.50

summary = []


def spike_vector(*neurons):

    s = np.zeros(N, dtype=int)
    s[list(neurons)] = 1

    return s


def probe(weights, cues):

    net = RefractoryLIFNetwork(
        weights,
        refractory_ms=5.0
    )

    # Initialize sensory cue spikes
    net.S = spike_vector(*cues)
    net.J += net.W @ net.S

    net.V[net.S == 1] = net.v_reset
    net.remaining[net.S == 1] = 5.0

    counts = np.zeros(N, dtype=int)
    voltages = []
    spike_history = []

    external = np.zeros(N)

    for k in range(round(100 / DT)):

        v, s, _ = net.step(external, DT)

        counts += s
        voltages.append(v)
        spike_history.append(s)

    return (
        counts[2:4],
        np.array(voltages),
        np.array(spike_history)
    )


TESTS = [
    ("A_only", [A], [1, 0]),
    ("B_only", [B], [0, 1]),
    ("A_and_B", [A, B], [1, 1]),
    ("no_cue", [], [0, 0])
]


def evaluate(weights, tests):

    responses = []
    correct = 0

    for name, cues, expected in tests:

        counts, _, _ = probe(weights, cues)

        # Convert spike counts to binary responses
        response = (counts > 0).astype(int)

        success = np.array_equal(
            response, expected
        )

        correct += int(success)

        responses.append([
            name,
            *response.tolist(),
            *expected,
            bool(success)
        ])

    return correct / len(tests), responses


def run(
    name,
    associations,
    tests,
    learning=True,
    delay=10.0
):

    plasticity = TraceSTDP(
        W_INITIAL,
        MASK
    )

    before_accuracy, before = evaluate(
        plasticity.W, tests
    )

    history = [plasticity.W.copy()]

    # Repeated controlled association training
    for epoch in range(30):

        for cue, response in associations:

            # Long interval between training pairs
            plasticity.update(
                spike_vector(cue),
                dt=500.0,
                learning=learning
            )

            # Teaching event occurs after cue
            plasticity.update(
                spike_vector(response),
                dt=delay,
                learning=learning
            )

        history.append(plasticity.W.copy())

    # Remove temporary firing history.
    # Learned weights remain unchanged.
    plasticity.reset_traces()

    after_accuracy, after = evaluate(
        plasticity.W, tests
    )

    print(f"\n{name}")

    print("Learned weight matrix:")
    print(np.round(plasticity.W, 5))

    print(f"Before accuracy: {before_accuracy:.0%}")
    print(f"After accuracy: {after_accuracy:.0%}")

    for result in after:

        test, rx, ry, ex, ey, correct = result

        print(
            f"{test:12s} | "
            f"Response: [{rx}, {ry}] | "
            f"Expected: [{ex}, {ey}] | "
            f"Correct: {correct}"
        )

    summary.append([
        name,
        before_accuracy,
        after_accuracy,
        plasticity.W[X, A],
        plasticity.W[Y, A],
        plasticity.W[X, B],
        plasticity.W[Y, B]
    ])

    np.savez_compressed(
        RESULTS / f"{name}.npz",
        initial_weights=W_INITIAL,
        final_weights=plasticity.W,
        weight_history=history
    )

    with open(
        RESULTS / f"{name}_recall.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "cue",
            "response_X",
            "response_Y",
            "expected_X",
            "expected_Y",
            "correct"
        ])

        writer.writerows(after)

    # Visualize learned synaptic connections
    history = np.array(history)

    plt.figure(figsize=(9, 5))

    for i, j in zip(*np.where(MASK)):

        plt.plot(
            history[:, i, j],
            label=f"{LABELS[j]} -> {LABELS[i]}"
        )

    plt.axhline(
        0.60,
        linestyle="--",
        label="Transmission boundary"
    )

    plt.xlabel("Training epoch")
    plt.ylabel("Synaptic weight (nA)")
    plt.title(name)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close()


# Experiment A: Normal associative training
run(
    "paired_training",
    [(A, X), (B, Y)],
    TESTS
)

# Experiment B: Learning disabled
run(
    "fixed_control",
    [(A, X), (B, Y)],
    TESTS,
    learning=False
)

# Experiment C: Weak temporal association
run(
    "delayed_training",
    [(A, X), (B, Y)],
    TESTS,
    delay=100.0
)

# Experiment D: Learn different associations
SWAPPED_TESTS = [
    ("A_only", [A], [0, 1]),
    ("B_only", [B], [1, 0]),
    ("A_and_B", [A, B], [1, 1]),
    ("no_cue", [], [0, 0])
]

run(
    "swapped_training",
    [(A, Y), (B, X)],
    SWAPPED_TESTS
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
        "after_accuracy",
        "A_to_X",
        "A_to_Y",
        "B_to_X",
        "B_to_Y"
    ])

    writer.writerows(summary)

print("\nGEN-0009 completed.")
