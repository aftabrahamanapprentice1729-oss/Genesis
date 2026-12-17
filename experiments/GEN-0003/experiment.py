
from pathlib import Path
import sys
import csv

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.neurons.lif import LIFNeuron
from src.synapses.exponential import ExponentialSynapse

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
DURATION = 1000.0

# Name, excitatory weight, inhibitory weight,
# excitatory time constant, inhibitory time constant

CONDITIONS = [
    ("excitation_only", 0.5, 0.0, 10, 10),
    ("weak_inhibition", 0.5, 0.1, 10, 10),
    ("medium_inhibition", 0.5, 0.3, 10, 10),
    ("equal_inputs", 0.5, 0.5, 10, 10),
    ("strong_inhibition", 0.5, 0.7, 10, 10),
    ("fast_inhibition", 0.5, 0.5, 10, 5),
    ("slow_inhibition", 0.5, 0.5, 10, 20),
]

summary = []

for name, we, wi, tau_e, tau_i in CONDITIONS:

    excitatory = LIFNeuron()
    inhibitory = LIFNeuron()
    target = LIFNeuron()

    syn_e = ExponentialSynapse(
        weight=we,
        tau=tau_e
    )

    syn_i = ExponentialSynapse(
        weight=-wi,
        tau=tau_i
    )

    rows = [(0.0, 0.0, 0.0, 0.0, target.v, 0, 0, 0)]
    target_spikes = []

    for k in range(round(DURATION / DT)):

        t = (k + 1) * DT

        ie = syn_e.current
        ii = syn_i.current

        net_current = ie + ii

        _, se = excitatory.step(0.30, DT)
        _, si = inhibitory.step(0.30, DT)

        vt, st = target.step(net_current, DT)

        syn_e.decay(DT)
        syn_i.decay(DT)

        syn_e.receive(se)
        syn_i.receive(si)

        if st:
            target_spikes.append(t)

        rows.append((
            t,
            ie,
            ii,
            net_current,
            vt,
            se,
            si,
            st
        ))

    rate = len(target_spikes) * 1000 / DURATION

    with open(
        RESULTS / f"{name}.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow([
            "time_ms",
            "exc_current_nA",
            "inh_current_nA",
            "net_current_nA",
            "target_voltage_mV",
            "exc_spike",
            "inh_spike",
            "target_spike"
        ])

        writer.writerows(rows)

    times = [r[0] for r in rows]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 8),
        sharex=True
    )

    axes[0].plot(
        times, [r[1] for r in rows],
        label="Excitation"
    )
    axes[0].plot(
        times, [r[2] for r in rows],
        label="Inhibition"
    )
    axes[0].legend()
    axes[0].set_ylabel("Current (nA)")

    axes[1].plot(
        times, [r[3] for r in rows]
    )
    axes[1].set_ylabel("Net current (nA)")

    axes[2].plot(
        times, [r[4] for r in rows]
    )
    axes[2].axhline(-55, linestyle="--")

    axes[2].scatter(
        target_spikes,
        [-55] * len(target_spikes),
        s=10,
        label="Spikes"
    )
    axes[2].set_ylabel("Voltage (mV)")
    axes[2].set_xlabel("Time (ms)")
    axes[2].legend()

    fig.suptitle(f"GEN-0003 | {name}")
    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)

    summary.append([
        name, we, wi, tau_e, tau_i,
        len(target_spikes), rate
    ])

    print(f"{name}: {rate:.2f} Hz")

with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)
    writer.writerow([
        "condition",
        "exc_weight_nA",
        "inh_weight_magnitude_nA",
        "exc_tau_ms",
        "inh_tau_ms",
        "target_spikes",
        "firing_rate_Hz"
    ])

    writer.writerows(summary)

print("\nGEN-0003 completed.")
