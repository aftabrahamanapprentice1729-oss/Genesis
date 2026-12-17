

from pathlib import Path
import sys
import csv
import math

import numpy as np
import matplotlib.pyplot as plt

# Locate project root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.neurons.lif import LIFNeuron

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DT = 0.1
DURATION = 1000.0

CURRENTS = [
    0.00,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30
]

summary = []

for current in CURRENTS:

    # Fresh neuron for each experiment
    neuron = LIFNeuron()

    times = [0.0]
    voltages = [neuron.v]
    spikes = [0]
    spike_times = []

    for k in range(round(DURATION / DT)):

        voltage, spike = neuron.step(current, DT)
        time = (k + 1) * DT

        times.append(time)
        voltages.append(voltage)
        spikes.append(spike)

        if spike:
            spike_times.append(time)

    # Calculate theoretical firing latency
    v_inf = neuron.v_rest + neuron.resistance * current

    if v_inf > neuron.v_threshold:
        theoretical_latency = neuron.tau * math.log(
            (v_inf - neuron.v_rest)
            / (v_inf - neuron.v_threshold)
        )
    else:
        theoretical_latency = None

    first_spike = spike_times[0] if spike_times else None
    firing_rate = len(spike_times) * 1000 / DURATION

    # Save raw data
    name = f"current_{current:.2f}"

    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_ms", "voltage_mV", "spike"])
        writer.writerows(zip(times, voltages, spikes))

    # Generate voltage and spike plots
    plt.figure(figsize=(11, 4))

    plt.plot(times, voltages, label="Membrane voltage")

    plt.axhline(
        neuron.v_threshold,
        linestyle="--",
        label="Firing threshold"
    )

    plt.scatter(
        spike_times,
        [neuron.v_threshold] * len(spike_times),
        s=12,
        label="Spike events"
    )

    plt.xlabel("Time (ms)")
    plt.ylabel("Voltage (mV)")
    plt.title(f"GEN-0001 | Input current: {current} nA")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(RESULTS / f"{name}.png", dpi=180)
    plt.close()

    summary.append([
        current,
        len(spike_times),
        firing_rate,
        first_spike,
        theoretical_latency
    ])

    print(f"\nCurrent: {current:.2f} nA")
    print(f"Spike count: {len(spike_times)}")
    print(f"Firing rate: {firing_rate:.2f} Hz")
    print(f"First spike: {first_spike}")
    print(f"Theoretical latency: {theoretical_latency}")

with open(RESULTS / "summary.csv", "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "current_nA",
        "spike_count",
        "firing_rate_Hz",
        "first_spike_ms",
        "theoretical_latency_ms"
    ])

    writer.writerows(summary)

print("\nGEN-0001 current sweep completed.")
print(f"Results saved in: {RESULTS}")
