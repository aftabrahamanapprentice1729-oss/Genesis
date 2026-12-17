
from pathlib import Path
from copy import deepcopy

import sys
import csv
import json
import time

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.geometry.fractal import (
    N,
    EXCITATORY,
    INHIBITORY,
    ARCHITECTURES,
    build
)

from src.networks.refractory import (
    RefractoryLIFNetwork
)


RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]

CONDITIONS = (
    *ARCHITECTURES,
    "nonrecurrent"
)

DT = 1.0
STIMULUS_MS = 20.0

STIMULUS_STEPS = int(
    STIMULUS_MS / DT
)

N_SYMBOLS = 4

TRAIN_LENGTH = 1000
TEST_LENGTH = 500

WASHOUT = 32

LAGS = [0, 1, 2, 4, 8]

RIDGE = 0.05

BASE_CURRENT = 0.08
INPUT_CURRENT = 0.28

E_WEIGHT = 0.12
I_WEIGHT = -0.30

MEMORY_ROWS = []
DYNAMICS_ROWS = []
STRUCTURE_ROWS = []


# ==========================================
# 1. EXISTING LIF DYNAMICS
# ==========================================

def make_network(W):

    return RefractoryLIFNetwork(

        W.copy(),

        v_rest=-70.0,

        v_reset=-70.0,

        v_threshold=-55.0,

        resistance=100.0,

        tau_m=20.0,

        tau_s=10.0,

        refractory_ms=5.0
    )


# ==========================================
# 2. MATCHED SENSORY ORGANIZATION
# ==========================================

def input_currents(seed):

    rng = np.random.default_rng(
        seed + 10000
    )

    excitatory = rng.permutation(
        np.flatnonzero(EXCITATORY)
    )

    inhibitory = rng.permutation(
        np.flatnonzero(INHIBITORY)
    )

    excitatory = excitatory.reshape(4, 12)
    inhibitory = inhibitory.reshape(4, 4)

    currents = np.full(

        (N_SYMBOLS, N),

        BASE_CURRENT,

        dtype=float
    )

    for symbol in range(N_SYMBOLS):

        targets = np.concatenate([

            excitatory[symbol],

            inhibitory[symbol]
        ])

        currents[symbol, targets] += (
            INPUT_CURRENT
        )

    # Each symbol activates sixteen neurons,
    # including twelve E and four I neurons.

    assert np.all(

        (
            currents > BASE_CURRENT
        ).sum(axis=1) == 16
    )

    assert np.all(

        (
            currents > BASE_CURRENT
        ).sum(axis=0) == 1
    )

    return currents


def stimulus_sequences(seed):

    training_rng = np.random.default_rng(
        seed + 20000
    )

    testing_rng = np.random.default_rng(
        seed + 30000
    )

    training = training_rng.integers(

        N_SYMBOLS,

        size=TRAIN_LENGTH
    )

    testing = testing_rng.integers(

        N_SYMBOLS,

        size=TEST_LENGTH
    )

    return training, testing


# ==========================================
# 3. CONTINUOUS SENSORY EXPERIENCE
# ==========================================

def experience(W, currents, symbols):

    network = make_network(W)

    features = np.zeros(

        (len(symbols), 2 * N)
    )

    spike_totals = np.zeros(

        (len(symbols), N),

        dtype=int
    )

    for index, symbol in enumerate(symbols):

        counts = np.zeros(
            N, dtype=int
        )

        # Constant sensory current during
        # this stimulus interval.

        current = currents[symbol]

        for _ in range(STIMULUS_STEPS):

            voltage, spikes, _ = (
                network.step(
                    current, DT
                )
            )

            counts += spikes.astype(int)

        # No resetting between stimuli.
        #
        # Observe the spike count and final
        # membrane potential of every neuron.

        features[index, :N] = counts

        features[index, N:] = (
            voltage + 70.0
        ) / 15.0

        spike_totals[index] = counts

    assert np.all(
        np.isfinite(features)
    )

    np.testing.assert_array_equal(
        network.W, W
    )

    # Ignore the initial washout period.

    counts = spike_totals[WASHOUT:]

    duration_seconds = (

        len(counts)
        * STIMULUS_MS
        / 1000.0
    )

    firing_rates = (

        counts.sum(axis=0)

        / duration_seconds
    )

    metrics = {

        "mean_firing_hz": float(
            firing_rates.mean()
        ),

        "max_neuron_firing_hz": float(
            firing_rates.max()
        ),

        "excitatory_firing_hz": float(
            firing_rates[EXCITATORY].mean()
        ),

        "inhibitory_firing_hz": float(
            firing_rates[INHIBITORY].mean()
        ),

        "silent_neuron_fraction": float(
            np.mean(firing_rates == 0)
        ),

        "silent_interval_fraction": float(

            np.mean(
                counts.sum(axis=1) == 0
            )
        )
    }

    # Remove all external input.
    # Observe whether activity persists.

    quiet_spikes = []

    for _ in range(200):

        _, spikes, _ = network.step(

            np.zeros(N), DT
        )

        quiet_spikes.append(
            int(spikes.sum())
        )

    # Last 100 ms after stimulus withdrawal.

    metrics["quiet_late_firing_hz"] = (

        1000.0
        * sum(quiet_spikes[-100:])

        / (100 * DT * N)
    )

    return features, metrics


# ==========================================
# 4. EXTERNAL LINEAR MEMORY PROBE
# ==========================================

def decode(
    train_features,
    train_symbols,
    test_features,
    test_symbols,
    lag
):

    assert 0 <= lag <= WASHOUT

    train_index = np.arange(

        WASHOUT,

        len(train_symbols)
    )

    test_index = np.arange(

        WASHOUT,

        len(test_symbols)
    )

    X_train = train_features[
        train_index
    ].copy()

    X_test = test_features[
        test_index
    ].copy()

    # Past stimulus, not future stimulus.

    y_train = train_symbols[
        train_index - lag
    ]

    y_test = test_symbols[
        test_index - lag
    ]

    # Standardization uses training data only.

    mean = X_train.mean(axis=0)

    std = X_train.std(axis=0)

    std = np.where(
        std > 1e-6, std, 1.0
    )

    X_train = (
        X_train - mean
    ) / std

    X_test = (
        X_test - mean
    ) / std

    # Add an intercept feature.

    X_train = np.column_stack([

        X_train,

        np.ones(len(X_train))
    ])

    X_test = np.column_stack([

        X_test,

        np.ones(len(X_test))
    ])

    targets = np.eye(N_SYMBOLS)[
        y_train
    ]

    regularizer = np.eye(
        X_train.shape[1]
    )

    # Do not penalize the intercept.

    regularizer[-1, -1] = 0.0

    n = len(X_train)

    # Ridge regression:
    #
    # W = (X^T X/n + lambda I)^(-1)
    #     X^T Y/n
    #
    # Solve directly instead of computing
    # an explicit matrix inverse.

    weights = np.linalg.solve(

        X_train.T @ X_train / n

        + RIDGE * regularizer,

        X_train.T @ targets / n
    )

    scores = X_test @ weights

    predictions = np.argmax(
        scores, axis=1
    )

    assert np.all(
        np.isfinite(weights)
    )

    accuracy = float(np.mean(

        predictions == y_test
    ))

    confusion = np.zeros(

        (N_SYMBOLS, N_SYMBOLS),

        dtype=int
    )

    np.add.at(

        confusion,

        (y_test, predictions),

        1
    )

    return accuracy, confusion


# ==========================================
# 5. PERTURBATION RESPONSE
# ==========================================

def perturbation(W, currents, symbols):

    reference = make_network(W)

    # Establish a driven neural state.

    for symbol in symbols[:10]:

        for _ in range(STIMULUS_STEPS):

            reference.step(

                currents[symbol], DT
            )

    disturbed = deepcopy(reference)

    np.testing.assert_array_equal(

        reference.W,

        disturbed.W
    )

    rms_voltage = []

    disagreements = []

    affected = np.zeros(
        N, dtype=bool
    )

    pulse_neuron = int(

        np.flatnonzero(EXCITATORY)[0]
    )

    # Both brains receive identical stimuli.
    # Only one receives a brief extra pulse.

    for step in range(200):

        symbol = symbols[
            10 + step // STIMULUS_STEPS
        ]

        current = currents[symbol]

        perturbed_current = current.copy()

        if step < 5:

            perturbed_current[
                pulse_neuron
            ] += 0.4

        va, sa, _ = reference.step(
            current, DT
        )

        vb, sb, _ = disturbed.step(
            perturbed_current, DT
        )

        different = sa != sb

        affected |= different

        rms_voltage.append(

            float(np.sqrt(
                np.mean((va - vb) ** 2)
            ))
        )

        disagreements.append(

            float(np.mean(different))
        )

    rms_voltage = np.array(rms_voltage)
    disagreements = np.array(disagreements)

    metrics = {

        "perturb_affected_fraction": float(
            affected.mean()
        ),

        "perturb_peak_rms_mv": float(
            rms_voltage.max()
        ),

        "perturb_early_rms_mv": float(
            rms_voltage[:20].mean()
        ),

        "perturb_late_rms_mv": float(
            rms_voltage[-50:].mean()
        ),

        "perturb_late_spike_disagreement": float(
            disagreements[-50:].mean()
        )
    }

    return metrics, rms_voltage


# ==========================================
# 6. IMPLEMENTATION VALIDATION
# ==========================================

def self_test():

    # Isolated LIF neurons must remain
    # silent without external input.

    network = make_network(
        np.zeros((N, N))
    )

    for _ in range(100):

        voltage, spikes, _ = (
            network.step(
                np.zeros(N), DT
            )
        )

        assert not spikes.any()

        np.testing.assert_allclose(
            voltage, -70.0
        )

    # A linear decoder should recover
    # explicitly supplied one-hot inputs.

    symbols = np.tile(
        np.arange(N_SYMBOLS), 100
    )

    features = np.eye(N_SYMBOLS)[
        symbols
    ]

    accuracy, _ = decode(

        features,
        symbols,

        features,
        symbols,

        lag=0
    )

    assert np.isclose(accuracy, 1.0)

    # Validate all graph configurations.

    for seed in SEEDS:

        for architecture in ARCHITECTURES:

            W, xy, metadata = build(

                seed,

                architecture,

                E_WEIGHT,

                I_WEIGHT
            )

            assert W.shape == (N, N)

            assert xy.shape == (N, 2)

            assert metadata["edges"] == 512

        input_currents(seed)

    print(
        "Neural, geometric and decoder "
        "validation passed."
    )


# ==========================================
# 7. EVALUATE ONE BRAIN
# ==========================================

def evaluate(
    seed,
    architecture,
    W,
    xy,
    metadata,
    currents,
    training,
    testing
):

    start = time.perf_counter()

    train_features, _ = experience(

        W, currents, training
    )

    test_features, dynamics = experience(

        W, currents, testing
    )

    accuracies = []
    confusion_matrices = []

    for lag in LAGS:

        accuracy, confusion = decode(

            train_features,

            training,

            test_features,

            testing,

            lag
        )

        accuracies.append(accuracy)

        confusion_matrices.append(
            confusion
        )

        MEMORY_ROWS.append({

            "seed": seed,

            "architecture": architecture,

            "lag": lag,

            "delay_ms": (
                lag * STIMULUS_MS
            ),

            "accuracy": accuracy
        })

    perturb_metrics, response = perturbation(

        W, currents, testing
    )

    dynamics.update(perturb_metrics)

    dynamics["runtime_seconds"] = (

        time.perf_counter() - start
    )

    DYNAMICS_ROWS.append({

        "seed": seed,

        "architecture": architecture,

        **dynamics
    })

    STRUCTURE_ROWS.append({

        "seed": seed,

        "architecture": architecture,

        **metadata
    })

    np.savez_compressed(

        RESULTS / (
            f"{architecture}_{seed}.npz"
        ),

        weights=W,

        positions=xy,

        input_currents=currents,

        train_symbols=training,

        test_symbols=testing,

        train_features=train_features,

        test_features=test_features,

        lags=np.array(LAGS),

        accuracies=np.array(accuracies),

        confusion=np.array(
            confusion_matrices
        ),

        perturbation_rms=response
    )

    delayed_accuracy = float(
        np.mean(accuracies[1:])
    )

    print(

        f"{architecture:14s} | "

        f"Current: {accuracies[0]:.2%} | "

        f"Delayed mean: "
        f"{delayed_accuracy:.2%} | "

        f"Rate: "
        f"{dynamics['mean_firing_hz']:.2f} Hz | "

        f"Silent: "
        f"{dynamics['silent_neuron_fraction']:.2%}",

        flush=True
    )


# ==========================================
# 8. DIRECT INPUT CONTROL
# ==========================================

def direct_control(seed, training, testing):

    X_train = np.eye(N_SYMBOLS)[
        training
    ]

    X_test = np.eye(N_SYMBOLS)[
        testing
    ]

    for lag in LAGS:

        accuracy, _ = decode(

            X_train,
            training,

            X_test,
            testing,

            lag
        )

        MEMORY_ROWS.append({

            "seed": seed,

            "architecture": "direct_input",

            "lag": lag,

            "delay_ms": (
                lag * STIMULUS_MS
            ),

            "accuracy": accuracy
        })


# ==========================================
# 9. MAIN EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== SEED {seed} ===",
            flush=True
        )

        currents = input_currents(seed)

        training, testing = (
            stimulus_sequences(seed)
        )

        direct_control(
            seed, training, testing
        )

        for architecture in CONDITIONS:

            if architecture == "nonrecurrent":

                W = np.zeros((N, N))

                _, xy, _ = build(
                    seed, "random"
                )

                metadata = {

                    "edges": 0,

                    "local_fraction": np.nan,

                    "regional_fraction": np.nan,

                    "distant_fraction": np.nan,

                    "mean_edge_length": np.nan,

                    "accepted_swaps": 0
                }

            else:

                W, xy, metadata = build(

                    seed,

                    architecture,

                    E_WEIGHT,

                    I_WEIGHT
                )

            evaluate(

                seed,

                architecture,

                W,

                xy,

                metadata,

                currents,

                training,

                testing
            )


# ==========================================
# 10. DATA EXPORT
# ==========================================

def write_csv(path, rows):

    with open(
        path, "w", newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(
                rows[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(rows)


def accuracies_for(architecture, lag):

    return np.array([

        row["accuracy"]

        for row in MEMORY_ROWS

        if row["architecture"] == architecture

        and row["lag"] == lag
    ])


def delayed_score(architecture, seed):

    return float(np.mean([

        row["accuracy"]

        for row in MEMORY_ROWS

        if row["architecture"] == architecture

        and row["seed"] == seed

        and row["lag"] > 0
    ]))


def summarize():

    assert len(MEMORY_ROWS) == (

        len(SEEDS)

        * (len(CONDITIONS) + 1)

        * len(LAGS)
    )

    assert len(DYNAMICS_ROWS) == (

        len(SEEDS)

        * len(CONDITIONS)
    )

    write_csv(

        RESULTS / "memory.csv",

        MEMORY_ROWS
    )

    write_csv(

        RESULTS / "dynamics.csv",

        DYNAMICS_ROWS
    )

    write_csv(

        RESULTS / "structure.csv",

        STRUCTURE_ROWS
    )

    summary = []

    print("\n=== MEMORY RESULTS ===")

    for architecture in (
        *CONDITIONS, "direct_input"
    ):

        row = {

            "architecture": architecture
        }

        print(f"\n{architecture}")

        for lag in LAGS:

            values = accuracies_for(
                architecture, lag
            )

            assert len(values) == len(SEEDS)

            delay = int(
                lag * STIMULUS_MS
            )

            row[f"accuracy_{delay}ms"] = (
                values.mean()
            )

            row[f"std_{delay}ms"] = (
                values.std()
            )

            print(

                f"Delay {delay:3d} ms: "

                f"{values.mean():.2%} "

                f"+/- {values.std():.2%}"
            )

        delayed = np.array([

            delayed_score(
                architecture, seed
            )

            for seed in SEEDS
        ])

        row["mean_delayed_accuracy"] = (
            delayed.mean()
        )

        print(

            "Mean delayed accuracy:",

            f"{delayed.mean():.2%}"
        )

        summary.append(row)

    write_csv(

        RESULTS / "summary.csv",

        summary
    )

    print("\n=== PAIRED TOPOLOGY ANALYSIS ===")

    for control in (

        "random",

        "spatial",

        "modular",

        "nonrecurrent"
    ):

        differences = np.array([

            delayed_score("fractal", seed)

            - delayed_score(control, seed)

            for seed in SEEDS
        ])

        print(
            f"\nFractal vs {control}"
        )

        print(

            "Delayed accuracy difference:",

            f"{100 * differences.mean():+.2f} pp"
        )

        print(

            "Positive seeds:",

            int((differences > 0).sum()),

            "/", len(SEEDS)
        )

        print(

            "Per-seed differences (pp):",

            np.round(
                differences * 100, 3
            )
        )

    print("\n=== NEURAL DYNAMICS ===")

    for architecture in CONDITIONS:

        rows = [

            r for r in DYNAMICS_ROWS

            if r["architecture"] == architecture
        ]

        print(f"\n{architecture}")

        for name in rows[0]:

            if name in (
                "seed", "architecture"
            ):
                continue

            value = np.mean([

                r[name] for r in rows
            ])

            print(

                name,

                round(float(value), 5)
            )

    return summary


# ==========================================
# 11. VISUALIZATION
# ==========================================

def plots(summary):

    delays = [

        lag * STIMULUS_MS

        for lag in LAGS
    ]

    plt.figure(figsize=(9, 6))

    for row in summary:

        values = [

            100 * row[
                f"accuracy_{int(delay)}ms"
            ]

            for delay in delays
        ]

        plt.plot(

            delays,

            values,

            marker="o",

            label=row["architecture"]
        )

    plt.axhline(

        25,

        linestyle="--",

        color="gray",

        label="Chance expectation"
    )

    plt.xlabel("Stimulus delay (ms)")

    plt.ylabel("Decoding accuracy (%)")

    plt.ylim(0, 105)

    plt.title(
        "GEN-FRACTAL-0001 — Temporal Information"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(

        RESULTS / "memory_curves.png",

        dpi=150
    )

    plt.close()

    # Save actual generated graph
    # visualizations for seed 42.

    for architecture in ARCHITECTURES:

        with np.load(

            RESULTS / f"{architecture}_42.npz",

            allow_pickle=False

        ) as data:

            W = data["weights"]
            xy = data["positions"]

        target, source = np.nonzero(W)

        fig, ax = plt.subplots(
            figsize=(7, 7)
        )

        for t, s in zip(target, source):

            ax.plot(

                [xy[s, 0], xy[t, 0]],

                [xy[s, 1], xy[t, 1]],

                color=(

                    "#d97706"
                    if INHIBITORY[s]
                    else "#0d9488"
                ),

                alpha=0.12,

                linewidth=0.6
            )

        ax.scatter(

            xy[EXCITATORY, 0],

            xy[EXCITATORY, 1],

            s=32,

            color="#0d9488",

            label="Excitatory"
        )

        ax.scatter(

            xy[INHIBITORY, 0],

            xy[INHIBITORY, 1],

            s=32,

            color="#d97706",

            label="Inhibitory"
        )

        ax.set_title(

            architecture.title()
            + " — 64-neuron architecture"
        )

        ax.set_aspect("equal")

        ax.axis("off")

        ax.legend()

        fig.tight_layout()

        fig.savefig(

            RESULTS / f"{architecture}_brain.png",

            dpi=200
        )

        plt.close(fig)

    # Compare actual connectivity matrices
    # in hierarchical neuron-index order.

    fig, axes = plt.subplots(

        1, 4, figsize=(14, 4)
    )

    for ax, architecture in zip(

        axes, ARCHITECTURES
    ):

        with np.load(

            RESULTS / f"{architecture}_42.npz",

            allow_pickle=False

        ) as data:

            W = data["weights"]

        ax.imshow(

            W,

            cmap="RdBu_r",

            vmin=-0.30,

            vmax=0.30,

            interpolation="nearest"
        )

        for boundary in (15.5, 31.5, 47.5):

            ax.axhline(

                boundary,

                color="gray",

                linewidth=0.5
            )

            ax.axvline(

                boundary,

                color="gray",

                linewidth=0.5
            )

        ax.set_title(architecture)

        ax.set_xlabel("Source neuron")

    axes[0].set_ylabel("Target neuron")

    fig.tight_layout()

    fig.savefig(

        RESULTS / "connectivity_comparison.png",

        dpi=180
    )

    plt.close(fig)


# ==========================================
# 12. REPRODUCIBILITY
# ==========================================

def save_config():

    config = {

        "experiment": "GEN-FRACTAL-0001",

        "seeds": SEEDS,

        "neurons": N,

        "excitatory_neurons": 48,

        "inhibitory_neurons": 16,

        "recurrent_synapses": 512,

        "branching_factor": 4,

        "hierarchy_depth": 3,

        "fractal_scaling_ratio": 1 / 3,

        "dt_ms": DT,

        "stimulus_duration_ms": STIMULUS_MS,

        "train_stimuli": TRAIN_LENGTH,

        "test_stimuli": TEST_LENGTH,

        "washout_stimuli": WASHOUT,

        "lags": LAGS,

        "ridge": RIDGE,

        "base_current": BASE_CURRENT,

        "stimulus_current": INPUT_CURRENT,

        "excitatory_weight": E_WEIGHT,

        "inhibitory_weight": I_WEIGHT,

        "conditions": list(CONDITIONS),

        "recurrent_plasticity": False
    }

    with open(

        Path(__file__).parent / "config.json",

        "w"

    ) as f:

        json.dump(config, f, indent=4)


# ==========================================
# 13. EXECUTION
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== VALIDATION ===")

    self_test()

    save_config()

    experiment()

    summary = summarize()

    plots(summary)

    print(

        "\nTotal memory evaluations:",

        len(MEMORY_ROWS)
    )

    print(

        "Total neural configurations:",

        len(DYNAMICS_ROWS)
    )

    print(

        "Elapsed seconds:",

        time.perf_counter() - start
    )

    print("GEN-FRACTAL-0001 completed.")


if __name__ == "__main__":

    main()
