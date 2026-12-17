
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.synapses.stdp import STDPSynapse
from src.networks.refractory import (
    RefractoryLIFNetwork
)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
INITIAL_WEIGHT = 0.50
TRAINING_PAIRS = 30

summary = []


# Test whether neuron B responds
# to one spike from neuron A.
def probe(weight):

    W = np.array([
        [0, 0],
        [weight, 0]
    ], dtype=float)

    net = RefractoryLIFNetwork(
        W,
        refractory_ms=5.0
    )

    net.ignite(0)

    external = np.zeros(2)
    times = []
    voltages = []
    spike_times = []

    for k in range(round(100 / DT)):

        v, s, _ = net.step(external, DT)

        t = (k + 1) * DT

        times.append(t)
        voltages.append(v[1])

        if s[1]:
            spike_times.append(t)

    return {
        "spike_count": len(spike_times),
        "latency": (
            spike_times[0]
            if spike_times else None
        ),
        "times": times,
        "voltages": voltages,
        "spike_times": spike_times
    }


def run(name, delta_t, learning=True):

    synapse = STDPSynapse(
        weight=INITIAL_WEIGHT
    )

    before = probe(synapse.weight)

    history = [synapse.weight]

    # Controlled isolated spike-pair training.
    for trial in range(TRAINING_PAIRS):

        if learning:

            t_pre = trial * 500 + 150
            t_post = t_pre + delta_t

            synapse.update(t_pre, t_post)

        history.append(synapse.weight)

    after = probe(synapse.weight)

    print(f"\n{name}")
    print(f"Timing difference: {delta_t} ms")

    print(
        f"Initial weight: "
        f"{INITIAL_WEIGHT:.5f} nA"
    )

    print(
        f"Final weight: "
        f"{synapse.weight:.5f} nA"
    )

    print(
        "Before training:",
        before["spike_count"], "spikes"
    )

    print(
        "After training:",
        after["spike_count"], "spikes"
    )

    print("First spike latency:", after["latency"])

    summary.append([
        name,
        delta_t,
        learning,
        INITIAL_WEIGHT,
        synapse.weight,
        synapse.weight - INITIAL_WEIGHT,
        before["spike_count"],
        after["spike_count"],
        after["latency"]
    ])

    # Save raw data
    np.savez_compressed(
        RESULTS / f"{name}.npz",
        weight_history=history,
        before_times=before["times"],
        before_voltage=before["voltages"],
        before_spikes=before["spike_times"],
        after_times=after["times"],
        after_voltage=after["voltages"],
        after_spikes=after["spike_times"]
    )

    # Plot the learning process
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7)
    )

    axes[0].plot(history, marker="o")
    axes[0].axhline(
        0.60,
        linestyle="--",
        label="Analytical transmission boundary"
    )

    axes[0].set_xlabel("Training pair")
    axes[0].set_ylabel("Weight (nA)")
    axes[0].legend()

    axes[1].plot(
        before["times"],
        before["voltages"],
        label="Before training"
    )

    axes[1].plot(
        after["times"],
        after["voltages"],
        label="After training"
    )

    axes[1].scatter(
        after["spike_times"],
        [-55] * after["spike_count"],
        marker="x",
        label="Output spikes"
    )

    axes[1].axhline(-55, linestyle="--")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Neuron B voltage (mV)")
    axes[1].legend()

    fig.suptitle(f"GEN-0008 | {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)


# Experimental conditions
run("fixed_control", 10, learning=False)
run("causal_5ms", 5)
run("causal_10ms", 10)
run("causal_20ms", 20)
run("causal_50ms", 50)
run("causal_100ms", 100)
run("reverse_10ms", -10)
run("simultaneous", 0)


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "delta_t_ms",
        "learning_enabled",
        "initial_weight_nA",
        "final_weight_nA",
        "weight_change_nA",
        "before_spikes",
        "after_spikes",
        "after_latency_ms"
    ])

    writer.writerows(summary)

print("\nGEN-0008 completed.")
