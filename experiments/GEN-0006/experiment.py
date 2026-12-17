
from pathlib import Path
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.networks.refractory import RefractoryLIFNetwork

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

DURATION = 3000.0
summary = []


def run(name, weight, dt=0.1, perturbation=0.0):

    W = np.array([
        [0, 0, weight],
        [weight, 0, 0],
        [0, weight, 0]
    ])

    net = RefractoryLIFNetwork(
        W, refractory_ms=5.0
    )

    net.ignite(0)

    external = np.zeros(3)
    steps = round(DURATION / dt)

    times = np.arange(steps + 1) * dt
    spikes = np.zeros((steps + 1, 3), dtype=int)
    spikes[0] = net.S

    applied = False
    perturbation_time = None

    for k in range(steps):

        t = k * dt

        # Perturb neuron 1 only when it is
        # outside its refractory period.
        if (
            perturbation != 0
            and not applied
            and t >= 1000
            and net.remaining[0] <= 1e-10
        ):
            net.V[0] += perturbation
            applied = True
            perturbation_time = t

        _, s, _ = net.step(external, dt)
        spikes[k + 1] = s

    def rate(start, end):
        mask = (times > start) & (times <= end)

        return (
            spikes[mask].sum() * 1000
            / (3 * (end - start))
        )

    pre_rate = rate(500, 1000)
    early_rate = rate(1100, 1600)
    late_rate = rate(2000, 3000)

    window_a = (times > 2500) & (times <= 2750)
    window_b = (times > 2750) & (times <= 3000)

    persistent = bool(
        np.all(spikes[window_a].sum(axis=0) > 0)
        and np.all(spikes[window_b].sum(axis=0) > 0)
    )

    n2_times = times[spikes[:, 1] == 1]
    first_n2 = n2_times[0] if len(n2_times) else None

    deviation = (
        abs(late_rate - pre_rate) / pre_rate * 100
        if pre_rate > 0 else None
    )

    np.savez_compressed(
        RESULTS / f"{name}.npz",
        times_ms=times,
        spikes=spikes,
        weight_nA=weight,
        dt_ms=dt,
        perturbation_mV=perturbation,
        perturbation_applied=applied,
        perturbation_time_ms=(
            perturbation_time
            if applied else np.nan
        )
    )

    summary.append([
        name,
        weight,
        dt,
        perturbation,
        applied,
        perturbation_time,
        first_n2,
        pre_rate,
        early_rate,
        late_rate,
        deviation,
        persistent
    ])

    print(
        f"{name:35s} | "
        f"Pre: {pre_rate:7.2f} Hz | "
        f"Late: {late_rate:7.2f} Hz | "
        f"Persistent: {persistent}"
    )

    return late_rate


# TEST A: Activation boundary
boundary_weights = [
    0.590, 0.592, 0.594,
    0.596, 0.598, 0.600,
    0.602, 0.604, 0.606,
    0.608, 0.610
]

boundary_rates = []

for w in boundary_weights:
    boundary_rates.append(
        run(f"boundary_{w:.3f}", w)
    )


# TEST B: Numerical convergence
for dt in [0.2, 0.1, 0.05, 0.025]:

    for w in [0.59, 0.60, 0.61, 0.65]:

        run(
            f"convergence_w{w}_dt{dt}",
            weight=w,
            dt=dt
        )


# TEST C: Perturbation and recovery
perturbations = [-10, -5, 0, 5, 10]
perturbation_rates = []

for dv in perturbations:

    perturbation_rates.append(
        run(
            f"perturbation_{dv:+d}mV",
            weight=0.65,
            perturbation=dv
        )
    )


# TEST D: Firing-rate anomaly
anomaly_weights = np.round(
    np.arange(0.75, 1.251, 0.025), 3
)

anomaly_rates = []

for w in anomaly_weights:

    anomaly_rates.append(
        run(f"anomaly_{w:.3f}", weight=w)
    )


# Export summary
with open(
    RESULTS / "summary.csv", "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "condition",
        "weight_nA",
        "dt_ms",
        "perturbation_mV",
        "perturbation_applied",
        "perturbation_time_ms",
        "first_n2_spike_ms",
        "pre_rate_Hz",
        "early_rate_Hz",
        "late_rate_Hz",
        "pre_post_deviation_percent",
        "persistent_activity"
    ])

    writer.writerows(summary)


# Generate plots
def save_plot(x, y, xlabel, filename):

    plt.figure(figsize=(10, 5))
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel("Late mean firing rate (Hz)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / filename, dpi=150)
    plt.close()


save_plot(
    boundary_weights,
    boundary_rates,
    "Synaptic weight (nA)",
    "activation_boundary.png"
)

save_plot(
    perturbations,
    perturbation_rates,
    "Voltage perturbation (mV)",
    "perturbation_recovery.png"
)

save_plot(
    anomaly_weights,
    anomaly_rates,
    "Synaptic weight (nA)",
    "firing_rate_anomaly.png"
)

print("\nGEN-0006 completed.")
print(f"Simulations: {len(summary)}")
