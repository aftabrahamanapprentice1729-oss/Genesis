
from pathlib import Path
from contextlib import contextmanager

import sys
import csv
import json
import time
import importlib.util

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.geometry.fractal import (
    N,
    EXCITATORY,
    INHIBITORY,
    coordinates,
    fractal_adjacency,
    validate,
    build
)


# ==========================================
# 1. PREVIOUS VALIDATED EXPERIMENTS
# ==========================================

spec = importlib.util.spec_from_file_location(
    "fractal2_reference",
    ROOT / "experiments"
    / "GEN-FRACTAL-0002" / "experiment.py"
)

previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)

ref = previous.ref

ORIGINAL_FACTORY = ref.make_network

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = [62, 63, 64, 65, 66]

EXPERIENCES = [
    (91, 101),
    (92, 102)
]

DT = ref.DT

REFERENCE_TAU = 10.0

TIMESCALES = [5.0, 10.0, 20.0]

PRIMARY_LAGS = [1, 2, 4, 8]

LAGS = [0, 1, 2, 4, 8, 16, 32]

CONDITIONS = [
    "random_uniform",
    "modular_uniform",
    "fractal_uniform",
    "fractal_hierarchical",
    "fractal_reversed",
    "fractal_shuffled",
    "random_mixed",
    "random_slow",
    "fractal_slow"
]

PRIMARY = "fractal_hierarchical"

ROWS = []
PAIRS = []

SCALE = previous.SCALE_MATRIX


# ==========================================
# 2. DISCRETE CHARGE NORMALIZATION
# ==========================================

def charge_multiplier(tau):

    if tau <= 0:
        raise ValueError("Invalid time constant")

    return (

        -np.expm1(-DT / tau)

        / -np.expm1(-DT / REFERENCE_TAU)
    )


def split_weights(W, tau_matrix):

    groups = []

    for tau in TIMESCALES:

        mask = (

            (W != 0)

            & (tau_matrix == tau)
        )

        if not mask.any():

            continue

        amplitude = charge_multiplier(tau)

        weights = np.where(

            mask,

            W * amplitude,

            0.0
        )

        groups.append({

            "tau": tau,

            "decay": np.exp(-DT / tau),

            "weights": weights
        })

    # Ensure every synapse belongs to
    # exactly one temporal component.

    original_edges = W != 0

    represented_edges = np.zeros(
        W.shape, dtype=int
    )

    integrated = np.zeros_like(W)

    for group in groups:

        weights = group["weights"]

        represented_edges += weights != 0

        integrated += (

            DT * weights

            / (1.0 - group["decay"])
        )

    np.testing.assert_array_equal(

        represented_edges,

        original_edges.astype(int)
    )

    expected = (

        DT * W

        / -np.expm1(
            -DT / REFERENCE_TAU
        )
    )

    # Verify integrated current preservation
    # separately for every individual synapse.

    np.testing.assert_allclose(

        integrated,

        expected,

        rtol=1e-12,

        atol=1e-12
    )

    return groups


# ==========================================
# 3. MULTISCALE LIF NETWORK
# ==========================================

class MultiscaleNetwork:

    VERSION = "1.0"

    def __init__(self, W, tau_matrix):

        self.W = W.copy()

        self.tau_matrix = (
            tau_matrix.copy()
        )

        # Preserve the original validated
        # membrane and refractory dynamics.

        self.base = ORIGINAL_FACTORY(W)

        self.groups = split_weights(
            W, tau_matrix
        )

        self.currents = np.zeros(

            (len(self.groups), N),

            dtype=float
        )

    def step(self, external_current, dt=DT):

        if not np.isclose(dt, DT):

            raise ValueError(
                "Unexpected integration step"
            )

        # The original simulator integrates
        # membrane potentials using the
        # previously accumulated total current.

        self.base.J = (
            self.currents.sum(axis=0)
        )

        voltage, spikes, _ = self.base.step(

            external_current,

            dt
        )

        # Replace the original single-timescale
        # synaptic update with separate currents.

        for i, group in enumerate(
            self.groups
        ):

            self.currents[i] = (

                group["decay"]
                * self.currents[i]

                + group["weights"] @ spikes
            )

        total = self.currents.sum(axis=0)

        self.base.J = total.copy()

        if not np.all(np.isfinite(total)):

            raise FloatingPointError(
                "Non-finite synaptic current"
            )

        return (

            voltage.copy(),

            spikes.copy(),

            total.copy()
        )


# ==========================================
# 4. MATCHED TIMESCALE ASSIGNMENT
# ==========================================

def uniform_timescale(W, tau):

    return np.where(
        W != 0, tau, 0.0
    )


def hierarchical_timescale(W, reverse=False):

    values = np.array(

        [20.0, 10.0, 5.0]

        if reverse

        else [5.0, 10.0, 20.0]
    )

    return np.where(

        W != 0,

        values[SCALE],

        0.0
    )


def shuffled_timescale(
    donor_W,
    donor_tau,
    target_W,
    seed
):

    rng = np.random.default_rng(seed)

    output = np.zeros_like(target_W)

    # Match each target neuron's excitatory
    # and inhibitory timescale distributions.
    #
    # Only their assignment to presynaptic
    # connections is randomized.

    for target in range(N):

        for cell_type in (
            EXCITATORY,
            INHIBITORY
        ):

            donor_sources = np.flatnonzero(

                (donor_W[target] != 0)

                & cell_type
            )

            target_sources = np.flatnonzero(

                (target_W[target] != 0)

                & cell_type
            )

            assert (

                len(donor_sources)

                == len(target_sources)
            )

            values = donor_tau[

                target,

                donor_sources
            ].copy()

            rng.shuffle(values)

            output[

                target,

                target_sources
            ] = values

            np.testing.assert_array_equal(

                np.sort(values),

                np.sort(
                    donor_tau[
                        target, donor_sources
                    ]
                )
            )

    assert np.all(

        output[target_W != 0] > 0
    )

    assert np.all(

        output[target_W == 0] == 0
    )

    return output


# ==========================================
# 5. CONSTRUCT EXPERIMENTAL BRAINS
# ==========================================

def construct(seed):

    random_W, random_xy, _ = build(

        seed,

        "random",

        ref.E_WEIGHT,

        ref.I_WEIGHT
    )

    modular_W, modular_xy, _ = build(

        seed,

        "modular",

        ref.E_WEIGHT,

        ref.I_WEIGHT
    )

    original = fractal_adjacency(seed)

    validate(original)

    A, _, _ = previous.hierarchical_rewire(

        original,

        seed + 1000,

        512
    )

    validate(A)

    source_weights = np.where(

        INHIBITORY,

        ref.I_WEIGHT,

        ref.E_WEIGHT
    )

    fractal_W = (

        A.astype(float)

        * source_weights[None, :]
    )

    fractal_xy = coordinates(r=1 / 3)

    hierarchical = hierarchical_timescale(
        fractal_W
    )

    shuffled = shuffled_timescale(

        fractal_W,

        hierarchical,

        fractal_W,

        seed + 40000
    )

    mixed = shuffled_timescale(

        fractal_W,

        hierarchical,

        random_W,

        seed + 50000
    )

    configurations = {

        "random_uniform": (

            random_W,

            uniform_timescale(random_W, 10),

            random_xy
        ),

        "modular_uniform": (

            modular_W,

            uniform_timescale(modular_W, 10),

            modular_xy
        ),

        "fractal_uniform": (

            fractal_W,

            uniform_timescale(fractal_W, 10),

            fractal_xy
        ),

        "fractal_hierarchical": (

            fractal_W,

            hierarchical,

            fractal_xy
        ),

        "fractal_reversed": (

            fractal_W,

            hierarchical_timescale(
                fractal_W, reverse=True
            ),

            fractal_xy
        ),

        "fractal_shuffled": (

            fractal_W,

            shuffled,

            fractal_xy
        ),

        "random_mixed": (

            random_W,

            mixed,

            random_xy
        ),

        "random_slow": (

            random_W,

            uniform_timescale(random_W, 20),

            random_xy
        ),

        "fractal_slow": (

            fractal_W,

            uniform_timescale(fractal_W, 20),

            fractal_xy
        )
    }

    for name, (W, taus, xy) in (
        configurations.items()
    ):

        validate(W != 0)

        split_weights(W, taus)

        assert np.count_nonzero(W) == 512

        assert xy.shape == (N, 2)

    return configurations


# ==========================================
# 6. REUSE EXISTING EXPERIMENTAL INSTRUMENTS
# ==========================================

@contextmanager
def use_multiscale(tau_matrix):

    # Temporarily supply the multiscale
    # implementation to the existing probes.
    #
    # The original source files are untouched.

    old_factory = ref.make_network

    def factory(W):

        return MultiscaleNetwork(
            W, tau_matrix
        )

    ref.make_network = factory

    try:

        yield

    finally:

        ref.make_network = old_factory


# ==========================================
# 7. VALIDATION AND REGRESSION
# ==========================================

def self_test():

    ref.self_test()

    assert np.isclose(

        charge_multiplier(10),

        1.0
    )

    assert charge_multiplier(5) > 1

    assert charge_multiplier(20) < 1

    # Independently check isolated
    # exponential impulse areas.

    for tau in TIMESCALES:

        decay = np.exp(-DT / tau)

        amplitude = charge_multiplier(tau)

        impulse = (

            amplitude

            * decay ** np.arange(1000)
        )

        numerical_area = (

            DT * impulse.sum()
        )

        expected_area = (

            DT

            / -np.expm1(
                -DT / REFERENCE_TAU
            )
        )

        assert np.isclose(

            numerical_area,

            expected_area,

            rtol=1e-10
        )

    # Confirm the new implementation exactly
    # reproduces uniform 10 ms LIF dynamics.

    W, _, _ = build(

        42,

        "random",

        ref.E_WEIGHT,

        ref.I_WEIGHT
    )

    baseline = ORIGINAL_FACTORY(W)

    candidate = MultiscaleNetwork(

        W,

        uniform_timescale(W, 10)
    )

    currents = ref.input_currents(43)

    rng = np.random.default_rng(42)

    sequence = rng.integers(
        4, size=100
    )

    for symbol in sequence:

        for _ in range(
            ref.STIMULUS_STEPS
        ):

            va, sa, ja = baseline.step(

                currents[symbol],

                DT
            )

            vb, sb, jb = candidate.step(

                currents[symbol],

                DT
            )

            np.testing.assert_allclose(

                va, vb,

                rtol=1e-10,

                atol=1e-10
            )

            np.testing.assert_array_equal(

                sa, sb
            )

            np.testing.assert_allclose(

                ja, jb,

                rtol=1e-10,

                atol=1e-10
            )

    # Check the complete existing feature
    # extraction and decoding pathway.

    original_features, _ = (
        ref.experience(
            W, currents, sequence
        )
    )

    with use_multiscale(
        uniform_timescale(W, 10)
    ):

        new_features, _ = (
            ref.experience(
                W, currents, sequence
            )
        )

    np.testing.assert_allclose(

        original_features,

        new_features,

        rtol=1e-10,

        atol=1e-10
    )

    print(

        "Charge normalization, LIF regression "
        "and feature regression passed."
    )


# ==========================================
# 8. EVALUATE ONE CONFIGURATION
# ==========================================

def evaluate(
    seed,
    input_seed,
    stream_seed,
    name,
    W,
    tau_matrix
):

    currents = ref.input_currents(
        input_seed
    )

    training, testing = (
        ref.stimulus_sequences(
            stream_seed
        )
    )

    start = time.perf_counter()

    with use_multiscale(tau_matrix):

        train_features, _ = (

            ref.experience(

                W,

                currents,

                training
            )
        )

        test_features, dynamics = (

            ref.experience(

                W,

                currents,

                testing
            )
        )

        perturbation, _ = (

            ref.perturbation(

                W,

                currents,

                testing
            )
        )

    accuracies = {}

    for lag in LAGS:

        accuracy, _ = ref.decode(

            train_features,

            training,

            test_features,

            testing,

            lag
        )

        delay = int(
            lag * ref.STIMULUS_MS
        )

        accuracies[
            f"accuracy_{delay}ms"
        ] = accuracy

    primary_score = np.mean([

        accuracies[
            f"accuracy_{int(lag * ref.STIMULUS_MS)}ms"
        ]

        for lag in PRIMARY_LAGS
    ])

    long_score = np.mean([

        accuracies["accuracy_320ms"],

        accuracies["accuracy_640ms"]
    ])

    row = {

        "seed": seed,

        "input_seed": input_seed,

        "stream_seed": stream_seed,

        "condition": name,

        "primary_memory": float(
            primary_score
        ),

        "long_memory": float(
            long_score
        ),

        **accuracies,

        **dynamics,

        **perturbation,

        "runtime_seconds": (

            time.perf_counter() - start
        )
    }

    ROWS.append(row)

    return row


# ==========================================
# 9. MAIN EXPERIMENT
# ==========================================

def experiment():

    for seed in SEEDS:

        print(

            f"\n=== TOPOLOGY SEED {seed} ===",

            flush=True
        )

        configurations = construct(seed)

        for name in CONDITIONS:

            W, taus, xy = (
                configurations[name]
            )

            records = []

            for input_seed, stream_seed in (
                EXPERIENCES
            ):

                result = evaluate(

                    seed,

                    input_seed,

                    stream_seed,

                    name,

                    W,

                    taus
                )

                records.append(result)

            primary = np.mean([

                r["primary_memory"]

                for r in records
            ])

            long_memory = np.mean([

                r["long_memory"]

                for r in records
            ])

            silence = max([

                r["silent_neuron_fraction"]

                for r in records
            ])

            np.savez_compressed(

                RESULTS / f"{name}_{seed}.npz",

                weights=W,

                positions=xy,

                synaptic_timescales=taus,

                effective_weights=sum(

                    group["weights"]

                    for group in split_weights(
                        W, taus
                    )
                )
            )

            print(

                f"{name:24s} | "

                f"Memory: {primary:.2%} | "

                f"Long: {long_memory:.2%} | "

                f"Silence: {silence:.2%}",

                flush=True
            )


# ==========================================
# 10. AGGREGATE STATISTICS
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


def select(name, seed=None):

    return [

        row for row in ROWS

        if row["condition"] == name

        and (

            seed is None

            or row["seed"] == seed
        )
    ]


def mean(rows, key):

    return float(np.mean([

        row[key] for row in rows
    ]))


def aggregate(rows):

    output = {

        "evaluations": len(rows),

        "primary_memory": mean(

            rows, "primary_memory"
        ),

        "long_memory": mean(

            rows, "long_memory"
        )
    }

    for lag in LAGS:

        delay = int(
            lag * ref.STIMULUS_MS
        )

        key = f"accuracy_{delay}ms"

        output[key] = mean(rows, key)

    for key in (

        "mean_firing_hz",

        "max_neuron_firing_hz",

        "silent_neuron_fraction",

        "quiet_late_firing_hz",

        "perturb_affected_fraction",

        "perturb_late_rms_mv"
    ):

        output[key] = mean(rows, key)

    output["worst_silent_fraction"] = max(

        row["silent_neuron_fraction"]

        for row in rows
    )

    output["silent_failure_count"] = sum(

        row["silent_neuron_fraction"] > 0.1

        for row in rows
    )

    return output


# ==========================================
# 11. MATCHED TOPOLOGY COMPARISONS
# ==========================================

def paired(candidate, control):

    differences = []

    for seed in SEEDS:

        a = select(candidate, seed)

        b = select(control, seed)

        assert len(a) == len(b) == (
            len(EXPERIENCES)
        )

        assert {

            (r["input_seed"], r["stream_seed"])

            for r in a

        } == {

            (r["input_seed"], r["stream_seed"])

            for r in b
        }

        difference = (

            mean(a, "primary_memory")

            - mean(b, "primary_memory")
        )

        long_difference = (

            mean(a, "long_memory")

            - mean(b, "long_memory")
        )

        differences.append(difference)

        PAIRS.append({

            "candidate": candidate,

            "control": control,

            "seed": seed,

            "primary_difference": difference,

            "long_difference": long_difference
        })

    differences = np.array(differences)

    print(

        f"\n{candidate} vs {control}"
    )

    print(

        "Memory difference:",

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

    return differences


# ==========================================
# 12. PREDETERMINED DECISION CRITERIA
# ==========================================

def assess(summary, comparisons):

    candidate = summary[PRIMARY]

    controls = [

        "fractal_uniform",

        "fractal_shuffled",

        "random_uniform",

        "modular_uniform",

        "random_mixed",

        "random_slow",

        "fractal_slow",

        "fractal_reversed"
    ]

    criteria = {

        "current_accuracy_at_least_95_percent":

            candidate["accuracy_0ms"] >= 0.95,

        "no_substantial_silence":

            candidate["silent_failure_count"] == 0
    }

    for control in controls:

        differences = comparisons[control]

        # Require 5 pp advantage over the
        # original random and modular references.
        #
        # Require 2 pp over the additional
        # mechanistic controls.

        threshold = (

            0.05

            if control in (

                "random_uniform",

                "modular_uniform"
            )

            else 0.02
        )

        criteria[
            f"advantage_over_{control}"
        ] = bool(

            differences.mean() >= threshold

            and (differences > 0).sum() >= 4
        )

    print("\n=== DECISION CRITERIA ===")

    for name, passed in criteria.items():

        print(

            name,

            "PASS" if passed else "FAIL"
        )

    passed = all(criteria.values())

    print(

        "\nPrimary architecture decision:",

        "ADOPT FOR FURTHER VALIDATION"

        if passed

        else "SUPERIORITY NOT ESTABLISHED"
    )

    with open(

        RESULTS / "decision.json",

        "w"
    ) as f:

        json.dump(

            {

                "criteria": {

                    k: bool(v)

                    for k, v in criteria.items()
                },

                "all_passed": passed
            },

            f,

            indent=4
        )


def summarize():

    expected = (

        len(SEEDS)

        * len(EXPERIENCES)

        * len(CONDITIONS)
    )

    assert len(ROWS) == expected

    assert len({

        (

            row["seed"],

            row["input_seed"],

            row["stream_seed"],

            row["condition"]
        )

        for row in ROWS

    }) == expected

    write_csv(

        RESULTS / "evaluations.csv",

        ROWS
    )

    summary = {}

    print("\n=== AGGREGATE RESULTS ===")

    for name in CONDITIONS:

        m = aggregate(select(name))

        summary[name] = m

        print(f"\n{name}")

        for key, value in m.items():

            print(

                key,

                round(float(value), 6)
            )

    write_csv(

        RESULTS / "summary.csv",

        [

            {

                "condition": name,

                **metrics
            }

            for name, metrics in (
                summary.items()
            )
        ]
    )

    print("\n=== PAIRED ANALYSIS ===")

    comparisons = {}

    for control in CONDITIONS:

        if control == PRIMARY:

            continue

        comparisons[control] = paired(

            PRIMARY,

            control
        )

    write_csv(

        RESULTS / "paired.csv",

        PAIRS
    )

    assess(summary, comparisons)

    return summary


# ==========================================
# 13. MEMORY AND BRAIN VISUALIZATIONS
# ==========================================

def plots(summary):

    delays = [

        int(lag * ref.STIMULUS_MS)

        for lag in LAGS
    ]

    plt.figure(figsize=(11, 7))

    for name, row in summary.items():

        values = [

            100 * row[
                f"accuracy_{delay}ms"
            ]

            for delay in delays
        ]

        plt.plot(

            delays,

            values,

            marker="o",

            label=name
        )

    plt.axhline(

        25,

        color="gray",

        linestyle="--",

        label="Chance expectation"
    )

    plt.xlabel("Stimulus delay (ms)")

    plt.ylabel("Decoding accuracy (%)")

    plt.ylim(0, 105)

    plt.xscale("symlog", linthresh=20)

    plt.xticks(delays, delays)

    plt.title(
        "GEN-FRACTAL-0003 — Multiscale Memory"
    )

    plt.legend(fontsize=9)

    plt.tight_layout()

    plt.savefig(

        RESULTS / "memory_curves.png",

        dpi=180
    )

    plt.close()

    # Compare primary memory performance.

    plt.figure(figsize=(11, 6))

    names = list(summary)

    values = [

        100 * summary[name]["primary_memory"]

        for name in names
    ]

    plt.bar(names, values)

    plt.ylabel("Mean delayed decoding (%)")

    plt.xticks(rotation=35, ha="right")

    plt.ylim(0, 100)

    plt.title("Primary Memory Comparison")

    plt.tight_layout()

    plt.savefig(

        RESULTS / "architecture_comparison.png",

        dpi=180
    )

    plt.close()

    # Plot actual temporal organization
    # of a predetermined topology.

    seed = SEEDS[0]

    names = [

        "fractal_hierarchical",

        "fractal_shuffled",

        "fractal_reversed"
    ]

    colors = {

        5.0: "#0d9488",

        10.0: "#d97706",

        20.0: "#8b5cf6"
    }

    fig, axes = plt.subplots(

        1, 3, figsize=(15, 5)
    )

    for ax, name in zip(axes, names):

        with np.load(

            RESULTS / f"{name}_{seed}.npz",

            allow_pickle=False
        ) as data:

            W = data["weights"]

            xy = data["positions"]

            taus = data[
                "synaptic_timescales"
            ]

        target, source = np.nonzero(W)

        for t, s in zip(target, source):

            ax.plot(

                [xy[s, 0], xy[t, 0]],

                [xy[s, 1], xy[t, 1]],

                color=colors[taus[t, s]],

                alpha=0.22,

                linewidth=0.8
            )

        ax.scatter(

            xy[EXCITATORY, 0],

            xy[EXCITATORY, 1],

            color="#0d9488",

            s=22,

            zorder=3
        )

        ax.scatter(

            xy[INHIBITORY, 0],

            xy[INHIBITORY, 1],

            color="#d97706",

            s=22,

            zorder=3
        )

        for tau, color in colors.items():

            ax.plot(

                [], [],

                color=color,

                label=f"{tau:g} ms"
            )

        ax.set_title(name)

        ax.set_aspect("equal")

        ax.axis("off")

        ax.legend(loc="lower center")

    fig.suptitle(

        "Multiscale Neural Architecture "
        f"— Seed {seed}"
    )

    fig.tight_layout()

    fig.savefig(

        RESULTS / "multiscale_brain.png",

        dpi=200
    )

    plt.close(fig)


# ==========================================
# 14. REPRODUCIBILITY CONFIGURATION
# ==========================================

def save_config():

    config = {

        "experiment": "GEN-FRACTAL-0003",

        "seeds": SEEDS,

        "sensory_experiences": EXPERIENCES,

        "conditions": CONDITIONS,

        "primary_candidate": PRIMARY,

        "neurons": N,

        "synapses": 512,

        "dt_ms": DT,

        "reference_tau_ms": REFERENCE_TAU,

        "timescales_ms": TIMESCALES,

        "stimulus_ms": ref.STIMULUS_MS,

        "primary_lags": PRIMARY_LAGS,

        "all_lags": LAGS,

        "train_length": ref.TRAIN_LENGTH,

        "test_length": ref.TEST_LENGTH,

        "washout": ref.WASHOUT,

        "ridge": ref.RIDGE,

        "charge_normalized": True,

        "fractal_rewiring_swaps": 512
    }

    with open(

        Path(__file__).parent / "config.json",

        "w"
    ) as f:

        json.dump(config, f, indent=4)


# ==========================================
# 15. EXECUTION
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

        "\nTotal neural evaluations:",

        len(ROWS)
    )

    print(

        "Elapsed seconds:",

        time.perf_counter() - start
    )

    print("GEN-FRACTAL-0003 completed.")


if __name__ == "__main__":

    main()
