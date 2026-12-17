
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.homeostatic import (
    HomeostaticNetwork
)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
DURATION = 16000.0
TARGET = 100.0

summary = []


def weights(w):
    return np.array([
        [0, 0, w],
        [w, 0, 0],
        [0, w, 0]
    ], dtype=float)


def run(name, eta):

    net = HomeostaticNetwork(
        weights(0.80),
        refractory_ms=5.0,
        target_rate=TARGET,
        tau_rate=200.0,
        eta=eta
    )

    net.ignite(0)

    steps = round(DURATION / DT)
    times = np.arange(steps + 1) * DT

    spikes = np.zeros((steps + 1, 3))
    rates = np.zeros((steps + 1, 3))
    thresholds = np.zeros((steps + 1, 3))

    thresholds[0] = net.v_threshold
    spikes[0] = net.S

    # Model an intrinsic current bias
    intrinsic_current = 0.18  # nA
    external = np.full(3, intrinsic_current)

    for k in range(steps):

        if k == round(4000 / DT):
            net.W = weights(1.20)

        if k == round(8000 / DT):
            net.W = weights(0.65)

        _, s, _ = net.step(external, DT)

        spikes[k + 1] = s
        rates[k + 1] = net.rate
        thresholds[k + 1] = net.v_threshold

    def mean_rate(start, end):
        mask = (
            (times > start)
            & (times <= end)
        )

        return (
            spikes[mask].sum(axis=0)
            * 1000 / (end - start)
        )

    phase_rates = [
        mean_rate(3000, 4000),
        mean_rate(7000, 8000),
        mean_rate(15000, 16000)
    ]

    # Measure error separately for every neuron
    error = np.mean(
        np.abs(
            np.array(phase_rates) - TARGET
        )
    )

    means = [
        float(np.mean(r))
        for r in phase_rates
    ]

    print(f"\n{name}")
    print(f"Adaptation rate: {eta}")
    print(f"Phase 1: {means[0]:.2f} Hz")
    print(f"Phase 2: {means[1]:.2f} Hz")
    print(f"Phase 3: {means[2]:.2f} Hz")
    print(f"Mean absolute error: {error:.2f} Hz")
    print("Final thresholds:", net.v_threshold)
    print("Individual phase rates:", phase_rates)

    summary.append([
        name,
        eta,
        *means,
        error,
        *net.v_threshold.tolist()
    ])

    np.savez_compressed(
        RESULTS / f"{name}.npz",
        times_ms=times,
        spikes=spikes,
        rates_Hz=rates,
        thresholds_mV=thresholds
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    for i in range(3):

        axes[0].plot(
            times / 1000,
            rates[:, i],
            label=f"N{i+1}"
        )

        axes[1].plot(
            times / 1000,
            thresholds[:, i]
        )

    axes[0].axhline(
        TARGET, linestyle="--",
        label="Target"
    )

    axes[0].set_ylabel("Rate (Hz)")
    axes[0].legend()

    axes[1].set_ylabel("Threshold (mV)")

    axes[2].eventplot([
        times[spikes[:, i] == 1] / 1000
        for i in range(3)
    ])

    axes[2].set_yticks(
        [0, 1, 2], ["N1", "N2", "N3"]
    )

    axes[2].set_xlabel("Time (seconds)")

    for ax in axes:
        ax.axvline(4, linestyle="--")
        ax.axvline(8, linestyle="--")

    fig.suptitle(f"GEN-0007 | {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=130
    )

    plt.close(fig)


run("fixed_threshold", eta=0.0)
run("slow_adaptation", eta=0.00005)
run("medium_adaptation", eta=0.0002)
run("fast_adaptation", eta=0.001)


with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "adaptation_rate",
        "phase1_rate_Hz",
        "phase2_rate_Hz",
        "phase3_rate_Hz",
        "mean_absolute_error_Hz",
        "final_threshold_n1_mV",
        "final_threshold_n2_mV",
        "final_threshold_n3_mV"
    ])

    writer.writerows(summary)

print("\nGEN-0007 completed.")
