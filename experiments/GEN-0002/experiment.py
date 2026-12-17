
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

WEIGHTS = [-0.20, 0.00, 0.05, 0.20, 0.50, 1.00]

summary = []

for weight in WEIGHTS:

    n1 = LIFNeuron()
    n2 = LIFNeuron()

    synapse = ExponentialSynapse(
        weight=weight,
        tau=10.0
    )

    rows = [(0.0, n1.v, n2.v, 0.0, 0, 0)]
    spikes1 = []
    spikes2 = []

    for k in range(round(DURATION / DT)):

        t = (k + 1) * DT

        # Synaptic input available at interval start
        syn_current = synapse.current

        # Advance both neurons
        v1, s1 = n1.step(0.30, DT)
        v2, s2 = n2.step(syn_current, DT)

        # Decay the existing synaptic current
        synapse.decay(DT)

        # Deliver new spike for the next interval
        synapse.receive(s1)

        if s1:
            spikes1.append(t)

        if s2:
            spikes2.append(t)

        rows.append((
            t, v1, v2,
            syn_current, s1, s2
        ))

    name = f"weight_{weight:+.2f}"

    with open(
        RESULTS / f"{name}.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "time_ms",
            "neuron1_voltage_mV",
            "neuron2_voltage_mV",
            "synaptic_current_used_nA",
            "neuron1_spike",
            "neuron2_spike"
        ])

        writer.writerows(rows)

    times = [r[0] for r in rows]
    voltage1 = [r[1] for r in rows]
    voltage2 = [r[2] for r in rows]
    currents = [r[3] for r in rows]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 9),
        sharex=True
    )

    axes[0].plot(times, voltage1)
    axes[0].set_ylabel("N1 (mV)")
    axes[0].axhline(-55, linestyle="--")

    axes[1].plot(times, currents)
    axes[1].set_ylabel("Synapse (nA)")

    axes[2].plot(times, voltage2)
    axes[2].set_ylabel("N2 (mV)")
    axes[2].axhline(-55, linestyle="--")

    axes[3].eventplot([spikes1, spikes2])
    axes[3].set_yticks([0, 1], ["N1", "N2"])
    axes[3].set_xlabel("Time (ms)")

    fig.suptitle(
        f"GEN-0002 | Synaptic weight: {weight} nA"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        dpi=150
    )

    plt.close(fig)

    first1 = spikes1[0] if spikes1 else None
    first2 = spikes2[0] if spikes2 else None

    summary.append([
        weight,
        len(spikes1),
        len(spikes2),
        first1,
        first2
    ])

    print(f"\nWeight: {weight:.2f} nA")
    print(f"Neuron 1 spikes: {len(spikes1)}")
    print(f"Neuron 2 spikes: {len(spikes2)}")
    print(f"Neuron 1 first spike: {first1}")
    print(f"Neuron 2 first spike: {first2}")

with open(
    RESULTS / "summary.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "weight_nA",
        "neuron1_spikes",
        "neuron2_spikes",
        "neuron1_first_spike_ms",
        "neuron2_first_spike_ms"
    ])

    writer.writerows(summary)

print("\nGEN-0002 weight sweep completed.")
