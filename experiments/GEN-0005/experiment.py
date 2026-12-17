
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

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
DURATION = 2000.0

WEIGHTS = [
    0.40, 0.50, 0.55, 0.58,
    0.59, 0.60, 0.61, 0.62,
    0.65, 0.70, 0.80, 1.00, 1.20
]

REFRACTORY_PERIODS = [0.0, 2.0, 5.0]

summary = []


def run(weight, refractory, recurrent, spark):

    W = np.array([
        [0, 0, weight if recurrent else 0],
        [weight, 0, 0],
        [0, weight, 0]
    ], dtype=float)

    net = RefractoryLIFNetwork(
        W,
        refractory_ms=refractory
    )

    if spark:
        net.ignite(0)

    steps = round(DURATION / DT)

    times = np.arange(steps + 1) * DT

    voltages = np.zeros((steps + 1, 3))
    currents = np.zeros((steps + 1, 3))
    spikes = np.zeros(
        (steps + 1, 3),
        dtype=int
    )

    voltages[0] = net.V
    currents[0] = net.J
    spikes[0] = net.S

    # No external stimulation whatsoever
    external = np.zeros(3)

    for k in range(steps):

        v, s, j = net.step(external, DT)

        voltages[k + 1] = v
        currents[k + 1] = j
        spikes[k + 1] = s

    # Exclude forced initial spike
    endogenous = spikes.copy()
    endogenous[0] = 0

    counts = endogenous.sum(axis=0)

    spike_times = [
        times[spikes[:, i] == 1]
        for i in range(3)
    ]

    first_n2 = (
        spike_times[1][0]
        if len(spike_times[1])
        else None
    )

    endogenous_times = times[
        endogenous.sum(axis=1) > 0
    ]

    last_spike = (
        endogenous_times[-1]
        if len(endogenous_times)
        else None
    )

    window_a = (
        (times > 1500)
        & (times <= 1750)
    )

    window_b = (
        (times > 1750)
        & (times <= 2000)
    )

    count_a = endogenous[window_a].sum(axis=0)
    count_b = endogenous[window_b].sum(axis=0)

    persistent = bool(
        np.all(count_a > 0)
        and np.all(count_b > 0)
    )

    final_rate = float(
        count_b.sum() / (3 * 0.25)
    )

    intervals = [
        np.diff(st)
        for st in spike_times
        if len(st) > 1
    ]

    min_isi = (
        float(np.min(np.concatenate(intervals)))
        if intervals else None
    )

    max_current = float(
        np.max(np.abs(currents))
    )

    topology = (
        "recurrent"
        if recurrent
        else "feedforward"
    )

    name = (
        f"{topology}_w{weight:.2f}"
        f"_ref{refractory:.1f}"
    )

    if not spark:
        name += "_no_spark"

    # Store complete trajectories efficiently
    np.savez_compressed(
        RESULTS / f"{name}.npz",
        times_ms=times,
        voltages_mV=voltages,
        currents_nA=currents,
        spikes=spikes,
        weights_nA=W,
        refractory_ms=refractory,
        dt_ms=DT,
        initial_spark=spark
    )

    # Plot selected representative conditions
    if weight in [0.50, 0.60, 0.80, 1.20]:

        fig, axes = plt.subplots(
            3, 1,
            figsize=(12, 8),
            sharex=True
        )

        for i in range(3):

            axes[0].plot(
                times,
                voltages[:, i],
                label=f"N{i+1}",
                linewidth=0.7
            )

            axes[1].plot(
                times,
                currents[:, i],
                label=f"N{i+1}",
                linewidth=0.7
            )

        axes[0].axhline(
            -55, linestyle="--"
        )

        axes[0].set_ylabel("Voltage (mV)")
        axes[1].set_ylabel("Current (nA)")

        axes[0].legend()
        axes[1].legend()

        axes[2].eventplot(spike_times)

        axes[2].set_yticks(
            [0, 1, 2],
            ["N1", "N2", "N3"]
        )

        axes[2].set_xlabel("Time (ms)")

        fig.suptitle(f"GEN-0005 | {name}")
        fig.tight_layout()

        fig.savefig(
            RESULTS / f"{name}.png",
            dpi=130
        )

        plt.close(fig)

    # Runtime validation
    if not spark:
        assert spikes.sum() == 0

    if refractory > 0 and min_isi is not None:
        assert min_isi >= refractory - 1e-8

    print(
        f"{name:40s} | "
        f"Spikes: {counts.sum():6d} | "
        f"Rate: {final_rate:8.2f} Hz | "
        f"Persistent: {persistent}"
    )

    return [
        name,
        weight,
        refractory,
        spark,
        *counts.tolist(),
        first_n2,
        last_spike,
        min_isi,
        max_current,
        final_rate,
        persistent
    ]


# Main parameter sweep
for refractory in REFRACTORY_PERIODS:

    for weight in WEIGHTS:

        summary.append(
            run(
                weight,
                refractory,
                recurrent=True,
                spark=True
            )
        )

# Feedforward controls
for refractory in REFRACTORY_PERIODS:

    summary.append(
        run(
            0.80,
            refractory,
            recurrent=False,
            spark=True
        )
    )

# No-spark controls
for refractory in REFRACTORY_PERIODS:

    summary.append(
        run(
            1.20,
            refractory,
            recurrent=True,
            spark=False
        )
    )

# Export summary
with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "weight_nA",
        "refractory_ms",
        "initial_spark",
        "n1_endogenous_spikes",
        "n2_endogenous_spikes",
        "n3_endogenous_spikes",
        "first_n2_spike_ms",
        "last_endogenous_spike_ms",
        "minimum_isi_ms",
        "maximum_synaptic_current_nA",
        "final_mean_rate_Hz",
        "persistent_activity"
    ])

    writer.writerows(summary)

print("\nGEN-0005 completed.")
print(f"Results saved in: {RESULTS}")
