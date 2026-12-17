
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

CHECKPOINTS = (
    ROOT / "experiments/ADAM-0001B/results"
)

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


def cosine(a, b):

    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return np.nan

    return float(
        np.dot(a, b) / denominator
    )


def temporal_representation(adam, result):

    # Divide neural activity into 10 ms bins
    spikes = result["spikes"][1:, adam.core]

    bin_steps = round(10 / adam.dt)

    bins = spikes.reshape(
        -1, bin_steps, len(adam.core)
    )

    # Spike count in each time window
    return bins.sum(axis=1)


def probe(adam, pattern):

    return adam.experience(
        pattern,
        teacher=None,
        learning=False,
        homeostasis=False
    )


summary = []


def analyse(name, adam):

    vertical = probe(adam, VERTICAL)
    horizontal = probe(adam, HORIZONTAL)
    blank = probe(adam, BLANK)

    v = vertical["core_rates"]
    h = horizontal["core_rates"]
    b = blank["core_rates"]

    vt = temporal_representation(adam, vertical)
    ht = temporal_representation(adam, horizontal)

    rate_similarity = cosine(v, h)
    temporal_similarity = cosine(vt, ht)

    print(f"\n=== {name.upper()} ===")

    print(
        "Rate similarity:",
        round(rate_similarity, 5)
    )

    print(
        "Temporal similarity:",
        round(temporal_similarity, 5)
    )

    print(
        "Blank core rate:",
        np.mean(b)
    )

    print(
        "Vertical prediction:",
        vertical["prediction"]
    )

    print(
        "Vertical latencies:",
        vertical["latencies"]
    )

    print(
        "Horizontal prediction:",
        horizontal["prediction"]
    )

    print(
        "Horizontal latencies:",
        horizontal["latencies"]
    )

    # Inspect output connections
    output_weights = adam.W[
        np.ix_(
            adam.output,
            adam.excitatory
        )
    ]

    output_similarity = cosine(
        output_weights[0],
        output_weights[1]
    )

    print(
        "Output weight similarity:",
        round(output_similarity, 5)
    )

    theta = adam.thresholds[adam.core]

    print(
        "Threshold range:",
        theta.min(), theta.max()
    )

    print(
        "Saturated thresholds:",
        np.sum(
            np.isclose(theta, -65)
            | np.isclose(theta, -40)
        )
    )

    summary.append([
        name,
        rate_similarity,
        temporal_similarity,
        output_similarity,
        np.mean(v),
        np.mean(h),
        np.mean(b),
        vertical["prediction"],
        horizontal["prediction"]
    ])

    # Save complete numerical representations
    np.savez_compressed(
        RESULTS / f"{name}.npz",
        vertical_rates=v,
        horizontal_rates=h,
        blank_rates=b,
        vertical_temporal=vt,
        horizontal_temporal=ht,
        output_weights=output_weights
    )

    # Human-readable plots
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 10)
    )

    neurons = np.arange(len(adam.core))

    axes[0].bar(
        neurons - 0.2, v,
        width=0.4, label="Vertical"
    )

    axes[0].bar(
        neurons + 0.2, h,
        width=0.4, label="Horizontal"
    )

    axes[0].set_ylabel("Firing rate (Hz)")
    axes[0].legend()

    axes[1].imshow(
        vt.T,
        aspect="auto",
        cmap="viridis"
    )

    axes[1].set_title("Vertical temporal activity")
    axes[1].set_ylabel("Core neuron")

    axes[2].imshow(
        ht.T,
        aspect="auto",
        cmap="viridis"
    )

    axes[2].set_title("Horizontal temporal activity")
    axes[2].set_ylabel("Core neuron")
    axes[2].set_xlabel("10 ms time window")

    fig.suptitle(name)
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)


# Untrained comparison
analyse("untrained", ADAM(seed=42))


# Previously trained checkpoints
for name in [
    "full_adam",
    "no_plasticity",
    "no_homeostasis",
    "no_recurrence"
]:

    adam = ADAM(
        seed=42,
        recurrent=(name != "no_recurrence")
    )

    adam.load(
        CHECKPOINTS / f"{name}_checkpoint.npz"
    )

    analyse(name, adam)


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "rate_similarity",
        "temporal_similarity",
        "output_weight_similarity",
        "vertical_rate_Hz",
        "horizontal_rate_Hz",
        "blank_rate_Hz",
        "vertical_prediction",
        "horizontal_prediction"
    ])

    writer.writerows(summary)

print("\nADAM-0002 completed.")
