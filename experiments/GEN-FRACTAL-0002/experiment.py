
from pathlib import Path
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
    NEURONS,
    EXCITATORY,
    INHIBITORY,
    coordinates,
    fractal_adjacency,
    strongly_connected,
    validate,
    build
)


# ==========================================
# 1. REUSE THE PREVIOUS EXPERIMENT
# ==========================================

OLD = ROOT / "experiments" / "GEN-FRACTAL-0001"

spec = importlib.util.spec_from_file_location(
    "fractal_reference",
    OLD / "experiment.py"
)

ref = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ref
spec.loader.exec_module(ref)

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

OLD_SEEDS = [42, 43, 44, 45, 46]
FRESH_SEEDS = [52, 53, 54, 55, 56]

BRAIN_SEEDS = OLD_SEEDS + FRESH_SEEDS

INPUT_SEEDS = [43, 71]
STREAM_SEEDS = [43, 83]

CONDITIONS = [
    "random",
    "modular",
    "fractal_exact",
    "fractal_mild",
    "fractal_strong"
]

SWAPS = {
    "fractal_mild": 64,
    "fractal_strong": 512
}

LAGS = ref.LAGS

ROWS = []
STRUCTURES = []
PAIRS = []


# ==========================================
# 2. HIERARCHICAL CONNECTION SCALES
# ==========================================

def connection_scale(target, source):

    # 0 = same local cluster
    # 1 = same major region
    # 2 = different major region

    return np.where(

        target // 4 == source // 4,

        0,

        np.where(
            target // 16 == source // 16,
            1,
            2
        )
    )


SCALE_MATRIX = connection_scale(
    NEURONS[:, None],
    NEURONS[None, :]
)


def scale_counts(A):

    counts = []

    for level in range(3):

        edges = A & (SCALE_MATRIX == level)

        counts.append(
            edges.sum(axis=0)
        )

        counts.append(
            edges.sum(axis=1)
        )

    return np.stack(counts)


# ==========================================
# 3. MEASURE XOR SYMMETRY
# ==========================================

def symmetry_score(A):

    overlaps = []

    for mask in range(1, 16):

        permutation = (

            4 * ((NEURONS // 4) ^ mask)

            + NEURONS % 4
        )

        transformed = A[
            np.ix_(permutation, permutation)
        ]

        overlap = np.count_nonzero(
            A & transformed
        ) / A.sum()

        overlaps.append(overlap)

    return float(np.mean(overlaps))


# ==========================================
# 4. CONTROLLED HIERARCHICAL REWIRING
# ==========================================

def hierarchical_rewire(
    original,
    seed,
    requested_swaps
):

    A = original.copy()

    rng = np.random.default_rng(seed)

    target, source = np.where(A)

    scales = connection_scale(
        target, source
    )

    blocks = []

    # Preserve individual cell subtypes
    # and hierarchical connection scales.
    #
    # Only regional and distant connections
    # are eligible for rewiring.

    for a in range(4):

        for b in range(4):

            for level in (1, 2):

                selected = (

                    (source % 4 == a)

                    & (target % 4 == b)

                    & (scales == level)
                )

                block = np.column_stack([

                    source[selected],

                    target[selected]
                ])

                if len(block) > 1:

                    blocks.append(block)

    assert len(blocks) > 0

    accepted = 0
    attempts = 0

    max_attempts = requested_swaps * 100

    while (
        accepted < requested_swaps
        and attempts < max_attempts
    ):

        attempts += 1

        block = blocks[
            rng.integers(len(blocks))
        ]

        i, j = rng.integers(
            len(block), size=2
        )

        s, t = block[i]
        u, v = block[j]

        # Prevent duplicate connections
        # and self-connections.

        if (

            s == u
            or t == v
            or s == v
            or u == t
            or A[v, s]
            or A[t, u]
        ):

            continue

        # Preserve each connection's
        # hierarchical scale.

        if connection_scale(v, s) != (
            connection_scale(t, s)
        ):

            continue

        if connection_scale(t, u) != (
            connection_scale(v, u)
        ):

            continue

        # Perform the degree-preserving swap.

        A[t, s] = False
        A[v, u] = False

        A[v, s] = True
        A[t, u] = True

        block[i, 1] = v
        block[j, 1] = t

        accepted += 1

    assert accepted == requested_swaps, (
        "Unable to complete requested swaps"
    )

    validate(A)

    assert strongly_connected(A)

    # Verify per-neuron connection counts
    # at every hierarchical scale.

    np.testing.assert_array_equal(

        scale_counts(original),

        scale_counts(A)
    )

    # Local connectivity must remain identical.

    np.testing.assert_array_equal(

        original & (SCALE_MATRIX == 0),

        A & (SCALE_MATRIX == 0)
    )

    return A, accepted, attempts


# ==========================================
# 5. CONSTRUCT ALL FIVE ARCHITECTURES
# ==========================================

def construct(seed):

    original = fractal_adjacency(seed)

    validate(original)

    assert np.isclose(
        symmetry_score(original),
        1.0
    )

    source_weights = np.where(

        INHIBITORY,

        ref.I_WEIGHT,

        ref.E_WEIGHT
    )

    networks = {}

    for name in CONDITIONS:

        accepted = 0
        attempts = 0

        if name in ("random", "modular"):

            W, xy, metadata = build(

                seed,

                name,

                ref.E_WEIGHT,

                ref.I_WEIGHT
            )

            A = W != 0

            accepted = metadata[
                "accepted_swaps"
            ]

            attempts = 12000

        else:

            if name == "fractal_exact":

                A = original.copy()

            else:

                A, accepted, attempts = (
                    hierarchical_rewire(

                        original,

                        seed + 1000,

                        SWAPS[name]
                    )
                )

            W = (

                A.astype(float)

                * source_weights[None, :]
            )

            xy = coordinates(r=1 / 3)

        validate(A)

        assert np.allclose(

            W,

            A * source_weights[None, :]
        )

        target, source = np.where(A)

        scales = connection_scale(
            target, source
        )

        symmetry = symmetry_score(A)

        retained = float(

            np.count_nonzero(A & original)

            / original.sum()
        )

        eigenvalues = np.linalg.eigvals(W)

        metadata = {

            "seed": seed,

            "architecture": name,

            "seed_group": (
                "original"
                if seed in OLD_SEEDS
                else "fresh"
            ),

            "edges": int(A.sum()),

            "symmetry": symmetry,

            "original_edge_fraction": retained,

            "local_fraction": float(
                np.mean(scales == 0)
            ),

            "regional_fraction": float(
                np.mean(scales == 1)
            ),

            "distant_fraction": float(
                np.mean(scales == 2)
            ),

            "accepted_swaps": accepted,

            "attempted_swaps": attempts,

            "spectral_radius": float(
                np.abs(eigenvalues).max()
            ),

            "max_real_eigenvalue": float(
                eigenvalues.real.max()
            )
        }

        networks[name] = (W, xy, metadata)

    exact = networks["fractal_exact"][2]
    mild = networks["fractal_mild"][2]
    strong = networks["fractal_strong"][2]

    assert (

        strong["symmetry"]

        < mild["symmetry"]

        < exact["symmetry"]
    )

    return networks


# ==========================================
# 6. VALIDATION
# ==========================================

def self_test():

    # Reuse the original neural and
    # decoder validation procedures.

    ref.self_test()

    graphs = {}

    for seed in BRAIN_SEEDS:

        graphs[seed] = construct(seed)

        for name in CONDITIONS:

            W, xy, metadata = graphs[seed][name]

            assert W.shape == (N, N)
            assert xy.shape == (N, 2)

            assert metadata["edges"] == 512

            assert 0 <= metadata["symmetry"] <= 1

            assert np.all(np.isfinite(W))

            STRUCTURES.append(metadata)

            np.savez_compressed(

                RESULTS / f"{name}_{seed}.npz",

                weights=W,

                positions=xy,

                symmetry=metadata["symmetry"]
            )

        print(

            f"Seed {seed} | "

            f"Exact: "
            f"{graphs[seed]['fractal_exact'][2]['symmetry']:.3f} | "

            f"Mild: "
            f"{graphs[seed]['fractal_mild'][2]['symmetry']:.3f} | "

            f"Strong: "
            f"{graphs[seed]['fractal_strong'][2]['symmetry']:.3f}"
        )

    print(
        "All hierarchical invariants passed."
    )

    return graphs


# ==========================================
# 7. ORIGINAL SEED-43 REGRESSION
# ==========================================

def regression_test(graphs):

    path = OLD / "results" / "fractal_43.npz"

    if not path.exists():

        print(
            "Original checkpoint unavailable; "
            "checkpoint regression skipped."
        )

        return

    W, _, _ = graphs[43]["fractal_exact"]

    currents = ref.input_currents(43)

    training, testing = (
        ref.stimulus_sequences(43)
    )

    with np.load(
        path, allow_pickle=False
    ) as previous:

        np.testing.assert_array_equal(
            W, previous["weights"]
        )

        np.testing.assert_array_equal(
            currents,
            previous["input_currents"]
        )

        np.testing.assert_array_equal(
            training,
            previous["train_symbols"]
        )

        np.testing.assert_array_equal(
            testing,
            previous["test_symbols"]
        )

        features, _ = ref.experience(

            W, currents, testing
        )

        np.testing.assert_allclose(

            features,

            previous["test_features"],

            rtol=1e-10,

            atol=1e-10
        )

    print(
        "Original seed-43 neural trajectory "
        "regression passed."
    )


# ==========================================
# 8. EVALUATE A SINGLE CONFIGURATION
# ==========================================

def evaluate(
    brain_seed,
    input_seed,
    stream_seed,
    name,
    W,
    metadata
):

    currents = ref.input_currents(
        input_seed
    )

    training, testing = (
        ref.stimulus_sequences(
            stream_seed
        )
    )

    train_features, train_dynamics = (
        ref.experience(
            W, currents, training
        )
    )

    test_features, dynamics = (
        ref.experience(
            W, currents, testing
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

    delayed = float(np.mean([

        accuracies[
            f"accuracy_{int(lag * ref.STIMULUS_MS)}ms"
        ]

        for lag in LAGS

        if lag > 0
    ]))

    perturbation, _ = ref.perturbation(

        W, currents, testing
    )

    row = {

        "brain_seed": brain_seed,

        "input_seed": input_seed,

        "stream_seed": stream_seed,

        "architecture": name,

        "seed_group": metadata[
            "seed_group"
        ],

        "symmetry": metadata["symmetry"],

        "mean_delayed_accuracy": delayed,

        **accuracies,

        "train_silent_neuron_fraction":
            train_dynamics[
                "silent_neuron_fraction"
            ],

        **dynamics,

        **perturbation
    }

    ROWS.append(row)

    return row


# ==========================================
# 9. CROSSED EXPERIMENT
# ==========================================

def experiment(graphs):

    for brain_seed in BRAIN_SEEDS:

        print(

            f"\n=== BRAIN SEED {brain_seed} ===",

            flush=True
        )

        for name in CONDITIONS:

            W, _, metadata = (
                graphs[brain_seed][name]
            )

            records = []

            for input_seed in INPUT_SEEDS:

                for stream_seed in STREAM_SEEDS:

                    result = evaluate(

                        brain_seed,

                        input_seed,

                        stream_seed,

                        name,

                        W,

                        metadata
                    )

                    records.append(result)

                    # Save the precise seed-43
                    # crossed diagnostic.

                    if brain_seed == 43:

                        print(

                            f"  {name:16s} | "

                            f"Input {input_seed} | "

                            f"Stream {stream_seed} | "

                            f"Memory "
                            f"{result['mean_delayed_accuracy']:.2%} | "

                            f"Silent "
                            f"{result['silent_neuron_fraction']:.2%}",

                            flush=True
                        )

            mean_accuracy = np.mean([

                r["mean_delayed_accuracy"]

                for r in records
            ])

            max_silence = max(

                r["silent_neuron_fraction"]

                for r in records
            )

            print(

                f"{name:16s} | "

                f"Mean memory: {mean_accuracy:.2%} | "

                f"Max silence: {max_silence:.2%}",

                flush=True
            )


# ==========================================
# 10. SUMMARY HELPERS
# ==========================================

def write_csv(path, rows):

    with open(
        path, "w", newline=""
    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):

    return float(np.mean([

        r[key] for r in rows
    ]))


def aggregate(rows):

    output = {

        "evaluations": len(rows),

        "topology_seeds": len({

            r["brain_seed"]
            for r in rows
        }),

        "symmetry": mean(
            rows, "symmetry"
        ),

        "mean_delayed_accuracy": mean(

            rows,

            "mean_delayed_accuracy"
        )
    }

    for lag in LAGS:

        delay = int(
            lag * ref.STIMULUS_MS
        )

        key = f"accuracy_{delay}ms"

        output[key] = mean(
            rows, key
        )

    output.update({

        "mean_firing_hz": mean(
            rows, "mean_firing_hz"
        ),

        "mean_silent_fraction": mean(
            rows, "silent_neuron_fraction"
        ),

        "worst_silent_fraction": max(

            r["silent_neuron_fraction"]

            for r in rows
        ),

        "silent_failure_count": sum(

            r["silent_neuron_fraction"] > 0.10

            for r in rows
        ),

        "mean_quiet_late_firing_hz": mean(
            rows, "quiet_late_firing_hz"
        ),

        "mean_perturbation_affected_fraction":
            mean(
                rows,
                "perturb_affected_fraction"
            ),

        "mean_perturbation_late_rms":
            mean(
                rows,
                "perturb_late_rms_mv"
            )
    })

    return output


def select(name, seeds):

    return [

        r for r in ROWS

        if r["architecture"] == name

        and r["brain_seed"] in seeds
    ]


# ==========================================
# 11. TOPOLOGY-LEVEL PAIRED ANALYSIS
# ==========================================

def paired(candidate, control, seeds, group):

    differences = []

    for seed in seeds:

        a = select(candidate, [seed])
        b = select(control, [seed])

        assert len(a) == len(b) == 4

        a_keys = {

            (
                r["input_seed"],
                r["stream_seed"]
            )

            for r in a
        }

        b_keys = {

            (
                r["input_seed"],
                r["stream_seed"]
            )

            for r in b
        }

        assert a_keys == b_keys

        # Average over sensory conditions
        # before comparing topology seeds.
        #
        # Four experiences of the same
        # brain are not independent brains.

        difference = (

            mean(a, "mean_delayed_accuracy")

            - mean(b, "mean_delayed_accuracy")
        )

        differences.append(difference)

        PAIRS.append({

            "group": group,

            "candidate": candidate,

            "control": control,

            "brain_seed": seed,

            "difference": difference
        })

    differences = np.array(differences)

    print(

        f"\n{group}: "

        f"{candidate} vs {control}"
    )

    print(

        "Mean memory difference:",

        f"{100 * differences.mean():+.2f} pp"
    )

    print(

        "Positive topology seeds:",

        int((differences > 0).sum()),

        "/", len(seeds)
    )

    print(

        "Per-seed differences (pp):",

        np.round(
            differences * 100,
            3
        )
    )


# ==========================================
# 12. SUMMARIZE RESULTS
# ==========================================

def summarize():

    expected = (

        len(BRAIN_SEEDS)

        * len(INPUT_SEEDS)

        * len(STREAM_SEEDS)

        * len(CONDITIONS)
    )

    assert len(ROWS) == expected

    assert len({

        (
            r["brain_seed"],
            r["input_seed"],
            r["stream_seed"],
            r["architecture"]
        )

        for r in ROWS

    }) == expected

    write_csv(
        RESULTS / "evaluations.csv",
        ROWS
    )

    write_csv(
        RESULTS / "structure.csv",
        STRUCTURES
    )

    groups = {

        "all": BRAIN_SEEDS,

        "original": OLD_SEEDS,

        "fresh": FRESH_SEEDS
    }

    summary = []

    for group, seeds in groups.items():

        print(
            f"\n=== {group.upper()} RESULTS ==="
        )

        for name in CONDITIONS:

            rows = select(name, seeds)

            m = aggregate(rows)

            summary.append({

                "group": group,

                "architecture": name,

                **m
            })

            print(f"\n{name}")

            for key, value in m.items():

                print(
                    key,
                    round(float(value), 6)
                )

    write_csv(
        RESULTS / "summary.csv",
        summary
    )

    print("\n=== PAIRED ANALYSIS ===")

    for group, seeds in groups.items():

        for candidate in (

            "fractal_mild",

            "fractal_strong"
        ):

            for control in (

                "fractal_exact",

                "random",

                "modular"
            ):

                paired(

                    candidate,

                    control,

                    seeds,

                    group
                )

    write_csv(
        RESULTS / "paired.csv",
        PAIRS
    )

    seed43 = [

        r for r in ROWS

        if r["brain_seed"] == 43
    ]

    write_csv(
        RESULTS / "seed43_diagnostic.csv",
        seed43
    )

    return summary


# ==========================================
# 13. ACTUAL BRAIN VISUALIZATIONS
# ==========================================

def draw_brain(ax, W, xy, title):

    target, source = np.nonzero(W)

    for t, s in zip(target, source):

        ax.plot(

            [xy[s, 0], xy[t, 0]],

            [xy[s, 1], xy[t, 1]],

            color=(

                "#d97706"

                if INHIBITORY[s]

                else "#0d9488"
            ),

            alpha=0.14,

            linewidth=0.6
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

    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")


def plots(graphs, summary):

    # Memory curves for original
    # and fresh topology seeds.

    for group in (
        "all", "original", "fresh"
    ):

        plt.figure(figsize=(9, 6))

        for row in summary:

            if row["group"] != group:

                continue

            delays = [

                int(lag * ref.STIMULUS_MS)

                for lag in LAGS
            ]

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

                label=row["architecture"]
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
        plt.title(f"Memory — {group} seeds")
        plt.legend()
        plt.tight_layout()

        plt.savefig(

            RESULTS / f"memory_{group}.png",

            dpi=180
        )

        plt.close()

    # Predetermined brain examples:
    # original problematic seed 43
    # and first fresh topology seed 52.

    names = [

        "fractal_exact",

        "fractal_mild",

        "fractal_strong"
    ]

    for seed in (43, 52):

        fig, axes = plt.subplots(

            1, 3, figsize=(15, 5)
        )

        for ax, name in zip(axes, names):

            W, xy, metadata = graphs[seed][name]

            draw_brain(

                ax, W, xy,

                f"{name}\n"
                f"Symmetry = "
                f"{metadata['symmetry']:.3f}"
            )

        fig.suptitle(
            f"Hierarchical variation — Seed {seed}"
        )

        fig.tight_layout()

        fig.savefig(

            RESULTS / f"brain_variation_{seed}.png",

            dpi=200
        )

        plt.close(fig)

        fig, axes = plt.subplots(

            1, 5, figsize=(17, 4)
        )

        for ax, name in zip(
            axes, CONDITIONS
        ):

            W, _, _ = graphs[seed][name]

            ax.imshow(

                W,

                cmap="RdBu_r",

                vmin=-0.30,

                vmax=0.30,

                interpolation="nearest"
            )

            # Large structural regions.

            for boundary in (15.5, 31.5, 47.5):

                ax.axhline(

                    boundary,

                    color="black",

                    linewidth=0.5
                )

                ax.axvline(

                    boundary,

                    color="black",

                    linewidth=0.5
                )

            ax.set_title(name)
            ax.set_xlabel("Source neuron")

        axes[0].set_ylabel("Target neuron")

        fig.tight_layout()

        fig.savefig(

            RESULTS / f"connectivity_{seed}.png",

            dpi=180
        )

        plt.close(fig)

    # Relationship between XOR symmetry
    # and memory, averaged per topology.

    plt.figure(figsize=(8, 6))

    for name in names:

        x = []
        y = []

        for seed in BRAIN_SEEDS:

            rows = select(name, [seed])

            x.append(
                rows[0]["symmetry"]
            )

            y.append(

                100 * mean(

                    rows,

                    "mean_delayed_accuracy"
                )
            )

        plt.scatter(
            x, y, label=name
        )

    plt.xlabel("XOR symmetry score")
    plt.ylabel("Mean delayed decoding (%)")
    plt.title("Symmetry versus temporal memory")
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        RESULTS / "symmetry_vs_memory.png",

        dpi=180
    )

    plt.close()


# ==========================================
# 14. REPRODUCIBILITY CONFIGURATION
# ==========================================

def save_config():

    config = {

        "experiment": "GEN-FRACTAL-0002",

        "reference": "GEN-FRACTAL-0001",

        "original_brain_seeds": OLD_SEEDS,

        "fresh_brain_seeds": FRESH_SEEDS,

        "input_seeds": INPUT_SEEDS,

        "stream_seeds": STREAM_SEEDS,

        "conditions": CONDITIONS,

        "accepted_swaps": SWAPS,

        "rewiring_seed_offset": 1000,

        "neurons": N,

        "synapses": 512,

        "preserve_local_connectivity": True,

        "preserve_per_neuron_scale_counts": True,

        "excitatory_weight": ref.E_WEIGHT,

        "inhibitory_weight": ref.I_WEIGHT,

        "dt_ms": ref.DT,

        "stimulus_ms": ref.STIMULUS_MS,

        "train_length": ref.TRAIN_LENGTH,

        "test_length": ref.TEST_LENGTH,

        "lags": LAGS,

        "ridge": ref.RIDGE,

        "primary_candidate": "fractal_strong"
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

    print("\n=== STRUCTURAL VALIDATION ===")

    graphs = self_test()

    print("\n=== REGRESSION VALIDATION ===")

    regression_test(graphs)

    save_config()

    experiment(graphs)

    summary = summarize()

    plots(graphs, summary)

    print(

        "\nTotal neural evaluations:",

        len(ROWS)
    )

    print(

        "Elapsed seconds:",

        time.perf_counter() - start
    )

    print("GEN-FRACTAL-0002 completed.")


if __name__ == "__main__":

    main()
