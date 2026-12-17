
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.recurrent import RecurrentLIFNetwork

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
DURATION = 2000.0
STIM_DURATION = 50.0

WEIGHTS = [
    0.10, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.80, 1.00, 1.20
]

summary = []


def run_experiment(weight, recurrent, stimulus=True):

    # Row = receiver, column = sender
    W = np.array([
        [0, 0, weight if recurrent else 0],
        [weight, 0, 0],
        [0, weight, 0]
    ], dtype=float)

    network = RecurrentLIFNetwork(W)

    steps = round(DURATION / DT)

    times = np.arange(steps + 1) * DT
    voltages = np.zeros((steps + 1, 3))
    spikes = np.zeros((steps + 1, 3), dtype=int)
    currents = np.zeros((steps + 1, 3))

    voltages[0] = network.V

    for k in range(steps):

        external = np.zeros(3)

        # Stimulate only neuron 1
        if stimulus and k * DT < STIM_DURATION:
            external[0] = 0.30

        v, s, j = network.step(external, DT)

        voltages[k + 1] = v
        spikes[k + 1] = s
        currents[k + 1] = j

    topology = "recurrent" if recurrent else "feedforward"

    name = f"{topology}_{weight:.2f}"

    if not stimulus:
        name += "_no_stimulus"

    # Extract spike times
    spike_times = [
        times[spikes[:, i] == 1]
        for i in range(3)
    ]

    total_spikes = spikes.sum(axis=0)

    post_mask = times > STIM_DURATION
    post_spikes = int(spikes[post_mask].sum())

    # Two consecutive late observation windows
    window_a = (
        (times > 1500) & (times <= 1750)
    )

    window_b = (
        (times > 1750) & (times <= 2000)
    )

    count_a = spikes[window_a].sum(axis=0)
    count_b = spikes[window_b].sum(axis=0)

    persistent = bool(
        np.all(count_a > 0)
        and np.all(count_b > 0)
    )

    final_rate = float(
        count_b.sum() / (3 * 0.25)
    )

    active_times = times[
        spikes.sum(axis=1) > 0
    ]

    last_spike = (
        active_times[-1]
        if len(active_times)
        else None
    )

    # Export raw data
    data = np.column_stack([
        times,
        voltages,
        currents,
        spikes
    ])

    np.savetxt(
        RESULTS / f"{name}.csv",
        data,
        delimiter=",",
        header=(
            "time_ms,"
            "v1_mV,v2_mV,v3_mV,"
            "j1_nA,j2_nA,j3_nA,"
            "s1,s2,s3"
        ),
        comments="",
        fmt="%.8f"
    )

    # Create visualizations
    fig, axes = plt.subplots(
        3, 1,
        figsize=(13, 9),
        sharex=True
    )

    for i in range(3):
        axes[0].plot(
            times,
            voltages[:, i],
            label=f"N{i + 1}",
            linewidth=0.8
        )

        axes[1].plot(
            times,
            currents[:, i],
            label=f"N{i + 1}",
            linewidth=0.8
        )

    axes[0].axhline(
        -55, linestyle="--", alpha=0.5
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

    if stimulus:
        for ax in axes:
            ax.axvspan(
                0, STIM_DURATION,
                alpha=0.15
            )
            ax.axvline(
                STIM_DURATION,
                linestyle="--"
            )

    fig.suptitle(f"GEN-0004 | {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)

    print(
        f"{name:30s} | "
        f"Post spikes: {post_spikes:5d} | "
        f"Final rate: {final_rate:7.2f} Hz | "
        f"Persistent: {persistent}"
    )

    return [
        name,
        weight,
        stimulus,
        *total_spikes.tolist(),
        post_spikes,
        last_spike,
        final_rate,
        persistent
    ]


# Main recurrent and feedforward sweeps
for weight in WEIGHTS:
    for recurrent in [False, True]:
        summary.append(
            run_experiment(weight, recurrent)
        )

# Zero-stimulation control
summary.append(
    run_experiment(
        weight=1.20,
        recurrent=True,
        stimulus=False
    )
)

with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "weight_nA",
        "stimulus_enabled",
        "n1_spikes",
        "n2_spikes",
        "n3_spikes",
        "post_stimulus_spikes",
        "last_spike_ms",
        "final_mean_rate_Hz",
        "persistent_activity"
    ])

    writer.writerows(summary)

print("\nGEN-0004 completed.")
print(f"Results saved in: {RESULTS}")
