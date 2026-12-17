
from pathlib import Path
import sys
import csv
import json
import time
import importlib.util

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. IMPORT VALIDATED GENESIS COMPONENTS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.geometry.fractal import (
    N,
    EXCITATORY,
    INHIBITORY,
    coordinates,
    fractal_adjacency,
    strongly_connected,
    validate,
    build
)

from src.networks.refractory import (
    RefractoryLIFNetwork
)

spec = importlib.util.spec_from_file_location(
    "complexus_reference",
    ROOT / "experiments"
    / "GEN-FRACTAL-0003"
    / "experiment.py"
)

old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)

ref = old.ref
fractal2 = old.previous

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEEDS = [72, 73, 74, 75, 76]

EXPERIENCES = [
    (111, 121),
    (112, 122)
]

DT = float(ref.DT)
STEPS = ref.STIMULUS_STEPS

WASHOUT = 32
RIDGE = 0.05

LAGS = [0, 1, 2, 4, 8, 16, 32]
PRIMARY_DELAYS = [20, 40, 80, 160]

QUIET_STEPS = 1000
SWAP_ATTEMPTS = 6000

NOISE_STD = 0.03
LESION_FRACTION = 0.10

MUTATION = 0.01

GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))

JULIA_C = -0.8 + 0.156j

SOURCE_WEIGHTS = np.where(
    INHIBITORY,
    ref.I_WEIGHT,
    ref.E_WEIGHT
)

CHARGE_SCALE = old.charge_multiplier(20.0)

GEOMETRIES = {
    "GEO_random": ("random", 0.25),
    "HELIX_phyllo": ("phyllo", 0.25),
    "HELIX_log": ("log", 0.25),
    "HELIX_polar": ("polar", 0.25),
    "HELIX_distance": ("phyllo", 0.0),
    "JULIA_set": ("julia", 0.25),
    "JULIA_mandelbrot": ("mandelbrot", 0.25),
    "JULIA_distance": ("julia", 0.0)
}

MUTATION_GEOMETRIES = [
    "HELIX_phyllo",
    "HELIX_log",
    "HELIX_polar",
    "JULIA_set",
    "JULIA_mandelbrot"
]

PHASE_MODES = [
    "phase_damped",
    "phase_active",
    "phase_static",
    "phase_uncoupled",
    "hybrid",
    "hybrid_shuffled"
]

CONDITIONS = (
    ["NEXUS", "FRACTA"]
    + list(GEOMETRIES)
    + [
        "PHASE_damped",
        "PHASE_active",
        "PHASE_nonrotating",
        "PHASE_uncoupled",
        "PHASE_hybrid",
        "PHASE_hybrid_shuffled",
        "LIF_nonrecurrent"
    ]
)

ROWS = []
STRUCTURES = []
MUTATIONS = []
PAIRS = []


# ==========================================
# 2. COMPLEX MATHEMATICAL GEOMETRIES
# ==========================================

def farthest_points(pool, count=N):
    """
    Select spatially distributed points
    from a complex-valued point cloud.
    """

    pool = np.asarray(pool, dtype=complex)

    assert len(pool) >= count

    selected = np.empty(count, dtype=complex)

    selected[0] = pool[np.argmax(pool.real)]

    distance = np.abs(pool - selected[0]) ** 2

    for i in range(1, count):

        index = np.argmax(distance)

        selected[i] = pool[index]

        distance = np.minimum(
            distance,
            np.abs(pool - selected[i]) ** 2
        )

    assert len(np.unique(selected)) == count

    return selected


def julia_cloud(seed, delta=0.0):
    """
    Approximate a quadratic Julia set
    through randomized backward iteration.
    """

    rng = np.random.default_rng(seed)

    c = JULIA_C + delta

    # Begin from a fixed point of z² + c.

    z = (1 + np.sqrt(1 - 4 * c)) / 2

    signs = rng.choice(
        [-1, 1],
        size=6200
    )

    points = []

    for i, sign in enumerate(signs):

        z = sign * np.sqrt(z - c)

        if i >= 200:
            points.append(z)

    return np.asarray(points)


def mandelbrot_cloud(delta=0.0):
    """
    Finite-resolution escape-boundary sample.

    At delta = 0:
        z_next = z² + c

    Mutation:
        z_next = z² + delta*conj(z) + c
    """

    x = np.linspace(-2.1, 1.05, 260)
    y = np.linspace(-1.4, 1.4, 240)

    C = x[None, :] + 1j * y[:, None]

    Z = np.zeros_like(C)

    alive = np.ones(
        C.shape,
        dtype=bool
    )

    for _ in range(100):

        z = Z[alive]

        Z[alive] = (
            z * z
            + delta * z.conjugate()
            + C[alive]
        )

        alive &= np.abs(Z) <= 4.0

    # Identify surviving grid points
    # adjacent to an escaped point.

    core = alive[1:-1, 1:-1]

    surrounded = (
        alive[:-2, 1:-1]
        & alive[2:, 1:-1]
        & alive[1:-1, :-2]
        & alive[1:-1, 2:]
    )

    boundary = core & ~surrounded

    return C[1:-1, 1:-1][boundary]


def geometry(name, seed, delta=0.0):

    rng = np.random.default_rng(seed + 10000)

    n = np.arange(1, N + 1)

    if name == "random":

        z = (
            np.sqrt(rng.random(N))
            * np.exp(
                2j * np.pi * rng.random(N)
            )
        )

        pool = z.copy()

    elif name == "phyllo":

        z = (
            np.sqrt(n)
            * np.exp(
                1j * n * (
                    GOLDEN_ANGLE + delta
                )
            )
        )

        pool = z.copy()

    elif name == "log":

        z = np.exp(
            0.045 * n
            + 1j * n * (0.32 + delta)
        )

        pool = z.copy()

    elif name == "polar":

        ring = np.arange(N) // 16
        slot = np.arange(N) % 16

        radius = 0.3 + 0.24 * ring

        theta = (
            2 * np.pi * slot / 16
            + ring * (0.15 + delta)
        )

        z = radius * np.exp(1j * theta)

        pool = z.copy()

    elif name == "julia":

        pool = julia_cloud(
            seed + 20000,
            delta
        )

        z = farthest_points(pool)

    elif name == "mandelbrot":

        pool = mandelbrot_cloud(delta)

        z = farthest_points(pool)

    else:
        raise ValueError(name)

    # Normalize all geometries to a common
    # root-mean-square spatial radius.

    center = z.mean()

    scale = np.sqrt(
        np.mean(np.abs(z - center) ** 2)
    )

    assert scale > 0

    z = (z - center) / scale
    pool = (pool - center) / scale

    # Avoid confounding spatial arrangement
    # with deterministic excitatory/inhibitory IDs.

    permutation = np.random.default_rng(
        seed + 30000
    ).permutation(N)

    z = z[permutation]

    assert np.all(np.isfinite(z))

    assert np.isclose(
        np.mean(np.abs(z) ** 2),
        1.0
    )

    return z, pool


# ==========================================
# 3. GEOMETRY-DEPENDENT CONNECTIVITY
# ==========================================

def geometry_cost(z, angular_weight):

    distance = np.abs(
        z[:, None] - z[None, :]
    )

    theta = np.angle(z)

    angle_difference = (
        theta[:, None]
        - theta[None, :]
        - np.pi / 4
    )

    return (
        distance
        + angular_weight
        * (1 - np.cos(angle_difference))
    )


def geometry_rewire(
    initial,
    z,
    seed,
    angular_weight
):

    A = initial.copy()

    rng = np.random.default_rng(
        seed + 40000
    )

    cost = geometry_cost(
        z, angular_weight
    )

    targets, sources = np.where(A)

    blocks = []

    # Preserve source/target neuron subtypes
    # as well as incoming/outgoing degrees.

    for a in range(4):
        for b in range(4):

            selected = (
                (sources % 4 == a)
                & (targets % 4 == b)
            )

            block = np.column_stack([
                sources[selected],
                targets[selected]
            ])

            if len(block) > 1:
                blocks.append(block)

    last_connected = A.copy()

    for attempt in range(SWAP_ATTEMPTS):

        block = blocks[
            rng.integers(len(blocks))
        ]

        i, j = rng.integers(
            len(block), size=2
        )

        draw = rng.random()

        s, t = block[i]
        u, v = block[j]

        valid = not (
            s == u
            or t == v
            or s == v
            or u == t
            or A[v, s]
            or A[t, u]
        )

        if valid:

            change = (
                cost[v, s]
                + cost[t, u]
                - cost[t, s]
                - cost[v, u]
            )

            temperature = (
                0.8
                * (0.15 / 0.8) ** (
                    attempt / SWAP_ATTEMPTS
                )
            )

            accepted = (
                change <= 0
                or draw < np.exp(
                    -change / temperature
                )
            )

            if accepted:

                A[t, s] = False
                A[v, u] = False

                A[v, s] = True
                A[t, u] = True

                block[i, 1] = v
                block[j, 1] = t

        # Save connected checkpoints.
        # Never select a graph using task scores.

        if (attempt + 1) % 200 == 0:

            if strongly_connected(A):
                last_connected = A.copy()

    fallback = not strongly_connected(A)

    if fallback:
        A = last_connected

    validate(A)

    np.testing.assert_array_equal(
        A.sum(axis=0),
        initial.sum(axis=0)
    )

    np.testing.assert_array_equal(
        A.sum(axis=1),
        initial.sum(axis=1)
    )

    # Explicitly validate subtype degree counts.

    ids = np.arange(N)

    for subtype in range(4):

        mask = ids % 4 == subtype

        np.testing.assert_array_equal(
            A[:, mask].sum(axis=1),
            initial[:, mask].sum(axis=1)
        )

        np.testing.assert_array_equal(
            A[mask, :].sum(axis=0),
            initial[mask, :].sum(axis=0)
        )

    return A, fallback


def weighted(A):

    return (
        A.astype(float)
        * SOURCE_WEIGHTS[None, :]
    )


# ==========================================
# 4. CONSTRUCT THE ARCHITECTURES
# ==========================================

def construct(seed):

    nexus, xy, _ = build(
        seed,
        "random",
        ref.E_WEIGHT,
        ref.I_WEIGHT
    )

    initial = nexus != 0

    nexus_z = xy[:, 0] + 1j * xy[:, 1]

    nexus_z -= nexus_z.mean()

    nexus_z /= np.sqrt(
        np.mean(np.abs(nexus_z) ** 2)
    )

    original = fractal_adjacency(seed)

    A, _, _ = fractal2.hierarchical_rewire(
        original,
        seed + 1000,
        512
    )

    fractal = weighted(A)

    xy = coordinates(r=1 / 3)

    fractal_z = xy[:, 0] + 1j * xy[:, 1]

    fractal_z -= fractal_z.mean()

    fractal_z /= np.sqrt(
        np.mean(np.abs(fractal_z) ** 2)
    )

    configurations = {}

    def add(
        name,
        W,
        z,
        pool,
        mode="lif",
        fallback=False
    ):

        if np.any(W):
            validate(W != 0)

        configurations[name] = {
            "W": W.copy(),
            "z": z.copy(),
            "pool": pool.copy(),
            "mode": mode,
            "fallback": fallback
        }

    add(
        "NEXUS",
        nexus,
        nexus_z,
        nexus_z
    )

    add(
        "FRACTA",
        fractal,
        fractal_z,
        fractal_z
    )

    for name, (kind, angular) in (
        GEOMETRIES.items()
    ):

        z, pool = geometry(kind, seed)

        A, fallback = geometry_rewire(
            initial,
            z,
            seed,
            angular
        )

        add(
            name,
            weighted(A),
            z,
            pool,
            fallback=fallback
        )

    phase_names = [
        "PHASE_damped",
        "PHASE_active",
        "PHASE_nonrotating",
        "PHASE_uncoupled",
        "PHASE_hybrid",
        "PHASE_hybrid_shuffled"
    ]

    for name, mode in zip(
        phase_names, PHASE_MODES
    ):

        W = (
            np.zeros_like(nexus)
            if mode == "phase_uncoupled"
            else nexus
        )

        add(
            name,
            W,
            nexus_z,
            nexus_z,
            mode
        )

    add(
        "LIF_nonrecurrent",
        np.zeros_like(nexus),
        nexus_z,
        nexus_z
    )

    assert list(configurations) == CONDITIONS

    return configurations


# ==========================================
# 5. VALIDATED LIF DYNAMICS
# ==========================================

def make_lif(W):

    return RefractoryLIFNetwork(
        W * CHARGE_SCALE,
        v_rest=-70,
        v_reset=-70,
        v_threshold=-55,
        resistance=100,
        tau_m=20,
        tau_s=20,
        refractory_ms=5.0
    )


# ==========================================
# 6. COMPLEX OSCILLATOR DYNAMICS
# ==========================================

def phase_parameters(seed):

    rng = np.random.default_rng(
        seed + 50000
    )

    period = rng.uniform(
        45, 90, N
    )

    orientation = np.exp(
        2j * np.pi * rng.random(N)
    )

    permutation = rng.permutation(N)

    return (
        2 * np.pi / period,
        orientation,
        permutation
    )


def phase_step(
    z,
    K,
    current,
    omega,
    orientation,
    mu,
    dt=DT
):

    # Bounded amplitude dynamics.
    # Time is measured in milliseconds.

    drive = (
        0.035
        * current / 0.28
        * orientation
    )

    change = (
        (mu - 0.04 * np.abs(z) ** 2) * z
        + 0.025 * (K @ z)
        + drive
    )

    # Split integration:
    # explicit amplitude/coupling update,
    # exact phase rotation.

    updated = (
        (z + dt * change)
        * np.exp(1j * omega * dt)
    )

    return updated


def phase_order(z):

    active = np.abs(z) > 1e-4

    if active.sum() < 2:
        return np.nan

    return float(
        np.abs(
            np.mean(
                z[active] / np.abs(z[active])
            )
        )
    )


# ==========================================
# 7. UNIFIED EXPERIMENTAL SIMULATOR
# ==========================================

def simulate(
    W,
    mode,
    seed,
    inputs,
    quiet=False
):

    start = time.perf_counter()

    is_lif = mode in (
        "lif",
        "hybrid",
        "hybrid_shuffled"
    )

    uses_phase = mode != "lif"

    net = make_lif(W) if is_lif else None

    z = np.zeros(N, dtype=complex)

    omega, orientation, permutation = (
        phase_parameters(seed)
    )

    if mode == "phase_static":
        omega = np.zeros(N)

    mu = (
        0.008
        if mode == "phase_active"
        else -0.025
    )

    # Fixed normalization preserves the
    # effect of removing recurrent edges.

    denominator = (
        6 * abs(ref.E_WEIGHT)
        + 2 * abs(ref.I_WEIGHT)
    )

    K = W.astype(complex) / denominator

    def advance(current):

        nonlocal z

        if uses_phase:

            z = phase_step(
                z,
                K,
                current,
                omega,
                orientation,
                mu
            )

        if is_lif:

            effective = current

            if uses_phase:

                modulation = (
                    0.025 * np.tanh(z.real)
                )

                if mode == "hybrid_shuffled":

                    modulation = modulation[
                        permutation
                    ]

                effective = current + modulation

            V, S, _ = net.step(
                effective, DT
            )

            return (V + 70) / 15, S

        return z.copy(), None

    X = np.zeros(
        (len(inputs), 2 * N)
    )

    driven = []

    phase_trace = []

    for t, current in enumerate(inputs):

        counts = np.zeros(N)

        for _ in range(STEPS):

            activity, spikes = advance(
                current
            )

            if spikes is not None:
                counts += spikes

        if is_lif:

            X[t, :N] = counts
            X[t, N:] = activity

        else:

            X[t, :N] = activity.real
            X[t, N:] = activity.imag

        driven.append(activity.copy())

        if uses_phase:
            phase_trace.append(z.copy())

    assert np.all(np.isfinite(X))

    driven = np.asarray(driven)

    result = {
        "X": X,
        "silent_fraction": np.nan,
        "mean_firing_hz": np.nan,
        "oscillator_inactive_fraction": np.nan,
        "quiet_late_firing_hz": np.nan,
        "quiet_activity_ratio": np.nan,
        "driven_phase_order": np.nan,
        "quiet_phase_order": np.nan,
        "quiet_trace": np.empty((0, N)),
        "phase_trace": np.asarray(phase_trace),
        "quiet_phase_trace": np.empty(
            (0, N), dtype=complex
        )
    }

    if is_lif:

        counts = X[WASHOUT:, :N]

        result["silent_fraction"] = float(
            np.mean(counts.sum(axis=0) == 0)
        )

        duration = (
            len(counts) * STEPS * DT / 1000
        )

        result["mean_firing_hz"] = float(
            counts.sum()
            / (N * duration)
        )

    if uses_phase:

        trace = np.asarray(phase_trace)

        result["oscillator_inactive_fraction"] = (
            float(
                np.mean(
                    np.max(
                        np.abs(trace[WASHOUT:]),
                        axis=0
                    ) < 1e-4
                )
            )
        )

        values = [
            phase_order(v)
            for v in trace[WASHOUT:]
        ]

        result["driven_phase_order"] = (
            finite_mean(values)
        )

    if quiet:

        trace = []
        phases = []
        spike_trace = []

        zero = np.zeros(N)

        for _ in range(QUIET_STEPS):

            activity, spikes = advance(zero)

            trace.append(activity.copy())

            if spikes is not None:
                spike_trace.append(spikes.copy())

            if uses_phase:
                phases.append(z.copy())

        trace = np.asarray(trace)

        assert np.all(np.isfinite(trace))

        late = trace[QUIET_STEPS // 2:]

        driven_rms = np.sqrt(
            np.mean(
                np.abs(driven[WASHOUT:]) ** 2
            )
        )

        late_rms = np.sqrt(
            np.mean(np.abs(late) ** 2)
        )

        result["quiet_activity_ratio"] = float(
            late_rms / max(driven_rms, 1e-12)
        )

        result["quiet_trace"] = trace

        if is_lif:

            spikes = np.asarray(spike_trace)

            late_spikes = spikes[
                QUIET_STEPS // 2:
            ]

            duration = (
                len(late_spikes) * DT / 1000
            )

            result["quiet_late_firing_hz"] = (
                float(
                    late_spikes.sum()
                    / (N * duration)
                )
            )

        if uses_phase:

            phases = np.asarray(phases)

            result["quiet_phase_trace"] = phases

            values = [
                phase_order(v)
                for v in phases[
                    QUIET_STEPS // 2:
                ]
            ]

            result["quiet_phase_order"] = (
                finite_mean(values)
            )

    result["runtime"] = (
        time.perf_counter() - start
    )

    return result


# ==========================================
# 8. MEMORY AND NONLINEAR DECODING
# ==========================================

def targets(symbols):

    indices = np.arange(
        WASHOUT,
        len(symbols)
    )

    output = {}

    for lag in LAGS:

        delay = int(
            lag * ref.STIMULUS_MS
        )

        output[f"accuracy_{delay}ms"] = (
            symbols[indices - lag],
            4
        )

    # XOR of one binary property from
    # each of the preceding two symbols.

    a = symbols[indices - 1] & 1
    b = symbols[indices - 2] & 1

    output["xor_accuracy"] = (
        a ^ b,
        2
    )

    return output


def fit_decoder(X, symbols):

    X = X[WASHOUT:]

    mean = X.mean(axis=0)
    std = X.std(axis=0)

    std = np.where(
        std > 1e-6, std, 1.0
    )

    X = (X - mean) / std

    X = np.column_stack([
        X, np.ones(len(X))
    ])

    labels = targets(symbols)

    Y = np.concatenate(
        [
            np.eye(classes)[y]
            for y, classes in labels.values()
        ],
        axis=1
    )

    regularizer = np.eye(X.shape[1])

    regularizer[-1, -1] = 0

    B = np.linalg.solve(
        X.T @ X / len(X)
        + RIDGE * regularizer,

        X.T @ Y / len(X)
    )

    return mean, std, B


def decode(model, X, symbols):

    mean, std, B = model

    X = (
        X[WASHOUT:] - mean
    ) / std

    X = np.column_stack([
        X,
        np.ones(len(X))
    ])

    prediction = X @ B

    labels = targets(symbols)

    offset = 0
    metrics = {}

    for name, (y, classes) in (
        labels.items()
    ):

        predicted = np.argmax(
            prediction[
                :,
                offset:offset + classes
            ],
            axis=1
        )

        metrics[name] = float(
            np.mean(predicted == y)
        )

        offset += classes

    metrics["primary_memory"] = float(
        np.mean([
            metrics[f"accuracy_{d}ms"]
            for d in PRIMARY_DELAYS
        ])
    )

    metrics["long_memory"] = float(
        np.mean([
            metrics["accuracy_320ms"],
            metrics["accuracy_640ms"]
        ])
    )

    return metrics


# ==========================================
# 9. EFFECTIVE NEURAL DIMENSIONALITY
# ==========================================

def effective_dimension(X):

    X = X[WASHOUT:]

    X = X - X.mean(axis=0)

    std = X.std(axis=0)

    X = X / np.where(
        std > 1e-6,
        std,
        1.0
    )

    singular_values = np.linalg.svd(
        X,
        compute_uv=False
    )

    eigenvalues = singular_values ** 2

    denominator = np.sum(
        eigenvalues ** 2
    )

    if denominator < 1e-12:
        return 0.0

    return float(
        eigenvalues.sum() ** 2
        / denominator
    )


# ==========================================
# 10. ROBUSTNESS PROBES
# ==========================================

def lesion(W, seed):

    rng = np.random.default_rng(seed)

    W = W.copy()

    target, source = np.nonzero(W)

    count = round(
        LESION_FRACTION * len(target)
    )

    if count:

        selected = rng.choice(
            len(target),
            count,
            replace=False
        )

        W[
            target[selected],
            source[selected]
        ] = 0

    return W


def noisy_inputs(inputs, seed):

    rng = np.random.default_rng(seed)

    return np.maximum(
        inputs
        + rng.normal(
            0,
            NOISE_STD,
            size=inputs.shape
        ),
        0.0
    )


# ==========================================
# 11. STRUCTURAL AND GENERATIVE MEASUREMENTS
# ==========================================

def structure(seed, name, config):

    W = config["W"]
    z = config["z"]

    A = W != 0

    target, source = np.where(A)

    edge_count = int(A.sum())

    U = A | A.T

    U = U.astype(float)

    degree = U.sum(axis=1)

    triangles = np.diag(
        U @ U @ U
    )

    denominator = (
        degree * (degree - 1)
    )

    clustering = np.divide(
        triangles,
        denominator,
        out=np.zeros(N),
        where=denominator > 0
    )

    STRUCTURES.append({
        "seed": seed,
        "architecture": name,
        "edges": edge_count,
        "connected": bool(
            strongly_connected(A)
        ),
        "mean_wiring_length": (
            float(
                np.mean(
                    np.abs(
                        z[target] - z[source]
                    )
                )
            )
            if edge_count else np.nan
        ),
        "mean_clustering": float(
            clustering.mean()
        ),
        "reciprocal_fraction": (
            float(
                np.sum(A & A.T) / edge_count
            )
            if edge_count else np.nan
        ),
        "spectral_radius": float(
            np.max(
                np.abs(
                    np.linalg.eigvals(W)
                )
            )
        ),
        "xor_symmetry": (
            fractal2.symmetry_score(A)
            if edge_count else np.nan
        ),
        "connected_checkpoint_fallback":
            config["fallback"]
    })


def generative_mutations(seed, configurations):

    initial = (
        configurations["NEXUS"]["W"] != 0
    )

    for name in MUTATION_GEOMETRIES:

        kind, angular = GEOMETRIES[name]

        original = configurations[name]

        z, pool = geometry(
            kind,
            seed,
            delta=MUTATION
        )

        A, fallback = geometry_rewire(
            initial,
            z,
            seed,
            angular
        )

        old_A = original["W"] != 0

        edge_retention = (
            np.sum(A & old_A)
            / old_A.sum()
        )

        distances = np.abs(
            original["z"][:, None]
            - z[None, :]
        )

        geometry_change = 0.5 * (
            distances.min(axis=0).mean()
            + distances.min(axis=1).mean()
        )

        MUTATIONS.append({
            "seed": seed,
            "architecture": name,
            "parameter_delta": MUTATION,
            "edge_retention": float(
                edge_retention
            ),
            "point_cloud_change": float(
                geometry_change
            ),
            "connected": bool(
                strongly_connected(A)
            ),
            "checkpoint_fallback": fallback
        })

        if seed == SEEDS[0]:

            np.savez_compressed(
                RESULTS
                / f"mutation_{name}.npz",

                original_z=original["z"],
                original_W=original["W"],
                mutated_z=z,
                mutated_W=weighted(A),
                mutated_pool=pool
            )


# ==========================================
# 12. EVALUATE ONE CONFIGURATION
# ==========================================

def evaluate(
    seed,
    name,
    config,
    input_seed,
    stream_seed
):

    W = config["W"]
    mode = config["mode"]

    currents = ref.input_currents(
        input_seed
    )

    train_symbols, test_symbols = (
        ref.stimulus_sequences(
            stream_seed
        )
    )

    train_inputs = currents[
        train_symbols
    ]

    test_inputs = currents[
        test_symbols
    ]

    train = simulate(
        W,
        mode,
        seed,
        train_inputs
    )

    clean = simulate(
        W,
        mode,
        seed,
        test_inputs,
        quiet=True
    )

    model = fit_decoder(
        train["X"],
        train_symbols
    )

    metrics = decode(
        model,
        clean["X"],
        test_symbols
    )

    # The decoder remains frozen during
    # noise and structural lesion probes.

    noise = simulate(
        W,
        mode,
        seed,
        noisy_inputs(
            test_inputs,
            stream_seed + 60000
        )
    )

    damaged = simulate(
        lesion(
            W,
            seed * 1000
            + stream_seed
            + 70000
        ),
        mode,
        seed,
        test_inputs
    )

    noisy_metrics = decode(
        model,
        noise["X"],
        test_symbols
    )

    lesion_metrics = decode(
        model,
        damaged["X"],
        test_symbols
    )

    row = {
        "seed": seed,
        "input_seed": input_seed,
        "stream_seed": stream_seed,
        "architecture": name,
        **metrics,

        "effective_dimension":
            effective_dimension(train["X"]),

        "noisy_memory":
            noisy_metrics["primary_memory"],

        "lesion_memory":
            lesion_metrics["primary_memory"],

        "noise_memory_drop":
            metrics["primary_memory"]
            - noisy_metrics["primary_memory"],

        "lesion_memory_drop":
            metrics["primary_memory"]
            - lesion_metrics["primary_memory"],

        "noisy_xor":
            noisy_metrics["xor_accuracy"],

        "lesion_xor":
            lesion_metrics["xor_accuracy"],

        "core_state_variables_per_unit":
            3 if mode == "lif"
            else 5 if mode.startswith("hybrid")
            else 2,

        "runtime_seconds": sum(
            x["runtime"]
            for x in (
                train, clean, noise, damaged
            )
        )
    }

    for key in (
        "silent_fraction",
        "mean_firing_hz",
        "oscillator_inactive_fraction",
        "quiet_late_firing_hz",
        "quiet_activity_ratio",
        "driven_phase_order",
        "quiet_phase_order"
    ):

        row[key] = clean[key]

    ROWS.append(row)

    # Save actual neural traces for
    # a predetermined representative seed.

    if (
        seed == SEEDS[0]
        and (input_seed, stream_seed)
        == EXPERIENCES[0]
    ):

        np.savez_compressed(
            RESULTS / f"trace_{name}.npz",

            features=clean["X"],
            quiet=clean["quiet_trace"],
            phase=clean["phase_trace"],
            quiet_phase=clean["quiet_phase_trace"],
            symbols=test_symbols
        )

    return row


# ==========================================
# 13. POSITIVE AND NEGATIVE CONTROLS
# ==========================================

def self_test():

    assert N == 64

    assert DT == 1.0

    assert ref.STIMULUS_MS == 20

    assert STEPS == 20

    print("Checking mathematical generators...")

    for kind in (
        "phyllo",
        "log",
        "polar",
        "julia",
        "mandelbrot"
    ):

        a, _ = geometry(kind, SEEDS[0])
        b, _ = geometry(kind, SEEDS[0])

        np.testing.assert_array_equal(a, b)

        assert len(np.unique(a)) == N

    # Verify equivalence with FRACTAL-0003's
    # charge-normalized random slow network.

    W, _, _ = build(
        42,
        "random",
        ref.E_WEIGHT,
        ref.I_WEIGHT
    )

    a = old.MultiscaleNetwork(
        W,
        old.uniform_timescale(W, 20)
    )

    b = make_lif(W)

    currents = ref.input_currents(43)

    rng = np.random.default_rng(42)

    for symbol in rng.integers(4, size=100):

        for _ in range(STEPS):

            va, sa, ja = a.step(
                currents[symbol], DT
            )

            vb, sb, jb = b.step(
                currents[symbol], DT
            )

            np.testing.assert_allclose(
                va, vb,
                atol=1e-10,
                rtol=1e-10
            )

            np.testing.assert_array_equal(
                sa, sb
            )

            np.testing.assert_allclose(
                ja, jb,
                atol=1e-10,
                rtol=1e-10
            )

    print("NEXUS regression passed.")

    # Check the oscillator update against
    # the equivalent real-valued equations.

    z = (
        rng.normal(0, 0.1, N)
        + 1j * rng.normal(0, 0.1, N)
    )

    omega, orientation, _ = (
        phase_parameters(42)
    )

    K = W / (
        6 * abs(ref.E_WEIGHT)
        + 2 * abs(ref.I_WEIGHT)
    )

    current = currents[0]

    expected = phase_step(
        z, K, current,
        omega, orientation,
        -0.025
    )

    x = z.real
    y = z.imag

    growth = -0.025 - 0.04 * (
        x * x + y * y
    )

    drive = (
        0.035 * current / 0.28
        * orientation
    )

    next_x = x + DT * (
        growth * x
        + 0.025 * (K @ x)
        + drive.real
    )

    next_y = y + DT * (
        growth * y
        + 0.025 * (K @ y)
        + drive.imag
    )

    angle = omega * DT

    real_result = (
        next_x * np.cos(angle)
        - next_y * np.sin(angle)
    )

    imag_result = (
        next_x * np.sin(angle)
        + next_y * np.cos(angle)
    )

    np.testing.assert_allclose(
        expected,
        real_result + 1j * imag_result
    )

    print("Complex/real equivalence passed.")

    # Decoder positive control:
    # Direct representation of current symbol.

    train, test = ref.stimulus_sequences(121)

    model = fit_decoder(
        np.eye(4)[train], train
    )

    direct = decode(
        model,
        np.eye(4)[test], test
    )

    assert direct["accuracy_0ms"] == 1.0

    # XOR positive control with explicit
    # information about both previous bits.

    def xor_features(symbols):

        index = (
            2 * (np.roll(symbols, 1) & 1)
            + (np.roll(symbols, 2) & 1)
        )

        return np.eye(4)[index]

    model = fit_decoder(
        xor_features(train),
        train
    )

    result = decode(
        model,
        xor_features(test),
        test
    )

    assert result["xor_accuracy"] == 1.0

    print("Decoder positive controls passed.")


# ==========================================
# 14. EXPERIMENT EXECUTION
# ==========================================

def experiment():

    for seed in SEEDS:

        print(
            f"\n=== TOPOLOGY SEED {seed} ===",
            flush=True
        )

        configurations = construct(seed)

        generative_mutations(
            seed,
            configurations
        )

        for name in CONDITIONS:

            config = configurations[name]

            structure(
                seed,
                name,
                config
            )

            np.savez_compressed(
                RESULTS / f"{name}_{seed}.npz",

                weights=config["W"],
                positions=config["z"],
                point_cloud=config["pool"],
                mode=config["mode"]
            )

            records = []

            for input_seed, stream_seed in (
                EXPERIENCES
            ):

                records.append(
                    evaluate(
                        seed,
                        name,
                        config,
                        input_seed,
                        stream_seed
                    )
                )

            print(
                f"{name:23s} | "
                f"Memory "
                f"{mean(records, 'primary_memory'):.2%} | "
                f"XOR "
                f"{mean(records, 'xor_accuracy'):.2%} | "
                f"Noise "
                f"{mean(records, 'noisy_memory'):.2%} | "
                f"Lesion "
                f"{mean(records, 'lesion_memory'):.2%} | "
                f"Dimension "
                f"{mean(records, 'effective_dimension'):.2f}",
                flush=True
            )


# ==========================================
# 15. RESULTS AND PAIRED COMPARISONS
# ==========================================

def finite_mean(values):

    values = np.asarray(
        values, dtype=float
    )

    valid = np.isfinite(values)

    if not valid.any():
        return np.nan

    return float(values[valid].mean())


def mean(rows, key):

    return finite_mean([
        row[key] for row in rows
    ])


def select(name, seed=None):

    return [
        row for row in ROWS
        if row["architecture"] == name
        and (
            seed is None
            or row["seed"] == seed
        )
    ]


def write_csv(filename, rows):

    with open(
        RESULTS / filename,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def paired(candidate, control):

    metrics = [
        "primary_memory",
        "long_memory",
        "xor_accuracy",
        "noisy_memory",
        "lesion_memory",
        "effective_dimension"
    ]

    for metric in metrics:

        differences = []

        for seed in SEEDS:

            a = select(candidate, seed)
            b = select(control, seed)

            assert len(a) == len(b) == 2

            assert {
                (r["input_seed"], r["stream_seed"])
                for r in a
            } == {
                (r["input_seed"], r["stream_seed"])
                for r in b
            }

            d = (
                mean(a, metric)
                - mean(b, metric)
            )

            differences.append(d)

            PAIRS.append({
                "candidate": candidate,
                "control": control,
                "metric": metric,
                "seed": seed,
                "difference": d
            })

        if metric in (
            "primary_memory",
            "xor_accuracy"
        ):

            differences = np.asarray(
                differences
            )

            print(
                f"{candidate} vs {control} | "
                f"{metric} | "
                f"{100 * differences.mean():+.2f} pp | "
                f"Positive: "
                f"{np.sum(differences > 0)}/5"
            )


def summarize():

    expected = (
        len(SEEDS)
        * len(CONDITIONS)
        * len(EXPERIENCES)
    )

    assert len(ROWS) == expected

    assert len({
        (
            r["seed"],
            r["input_seed"],
            r["stream_seed"],
            r["architecture"]
        )
        for r in ROWS
    }) == expected

    write_csv("evaluations.csv", ROWS)
    write_csv("structure.csv", STRUCTURES)
    write_csv("mutations.csv", MUTATIONS)

    summary = []

    excluded = {
        "seed",
        "input_seed",
        "stream_seed",
        "architecture"
    }

    for name in CONDITIONS:

        rows = select(name)

        item = {
            "architecture": name,
            "evaluations": len(rows)
        }

        for key in rows[0]:

            if key not in excluded:

                item[key] = mean(
                    rows, key
                )

        silence = [
            r["silent_fraction"]
            for r in rows
            if np.isfinite(
                r["silent_fraction"]
            )
        ]

        item["substantial_silence_failures"] = (
            sum(v > 0.10 for v in silence)
            if silence else np.nan
        )

        summary.append(item)

    write_csv("summary.csv", summary)

    print("\n=== AGGREGATE RESULTS ===")

    for row in sorted(
        summary,
        key=lambda r: r["primary_memory"],
        reverse=True
    ):

        print(
            f"{row['architecture']:23s} | "
            f"Memory "
            f"{row['primary_memory']:.2%} | "
            f"Long "
            f"{row['long_memory']:.2%} | "
            f"XOR "
            f"{row['xor_accuracy']:.2%} | "
            f"Dimension "
            f"{row['effective_dimension']:.2f}"
        )

    print("\n=== MATCHED COMPARISONS ===")

    for name in CONDITIONS:

        if name != "NEXUS":
            paired(name, "NEXUS")

    # Mechanism-specific controls.

    for candidate, control in (
        ("HELIX_phyllo", "HELIX_distance"),
        ("JULIA_set", "JULIA_distance"),
        ("HELIX_phyllo", "GEO_random"),
        ("JULIA_set", "GEO_random"),
        ("JULIA_mandelbrot", "GEO_random"),
        ("PHASE_damped", "PHASE_nonrotating"),
        ("PHASE_damped", "PHASE_uncoupled"),
        ("PHASE_active", "PHASE_damped"),
        ("PHASE_hybrid", "PHASE_hybrid_shuffled")
    ):

        paired(candidate, control)

    write_csv("paired.csv", PAIRS)

    return summary


# ==========================================
# 16. MULTI-OBJECTIVE SCREENING
# ==========================================

def pareto(summary):

    objectives = [
        "primary_memory",
        "xor_accuracy",
        "noisy_memory",
        "lesion_memory"
    ]

    # Compare like model classes.
    # Hybrid and pure oscillator resource
    # requirements differ from ordinary LIF.

    groups = {
        "lif": [
            "NEXUS",
            "FRACTA",
            *GEOMETRIES.keys(),
            "LIF_nonrecurrent"
        ],
        "oscillators": [
            "PHASE_damped",
            "PHASE_active",
            "PHASE_nonrotating",
            "PHASE_uncoupled"
        ],
        "hybrid": [
            "PHASE_hybrid",
            "PHASE_hybrid_shuffled"
        ]
    }

    result = {}

    for group, names in groups.items():

        candidates = [
            r for r in summary
            if r["architecture"] in names
        ]

        frontier = []

        for row in candidates:

            a = np.array([
                row[k] for k in objectives
            ])

            dominated = False

            for other in candidates:

                b = np.array([
                    other[k] for k in objectives
                ])

                if (
                    np.all(b >= a)
                    and np.any(b > a)
                ):

                    dominated = True
                    break

            if not dominated:

                frontier.append(
                    row["architecture"]
                )

        result[group] = frontier

    with open(
        RESULTS / "pareto.json",
        "w"
    ) as f:

        json.dump(
            result, f, indent=4
        )

    print("\n=== DESCRIPTIVE PARETO FRONTIERS ===")

    for group, names in result.items():
        print(group, ":", ", ".join(names))


# ==========================================
# 17. ACTUAL MATHEMATICAL BRAIN PLOTS
# ==========================================

def draw_brain(ax, z, W, pool=None):

    if pool is not None:

        ax.scatter(
            pool.real,
            pool.imag,
            s=0.5,
            color="#8b5cf6",
            alpha=0.18
        )

    targets, sources = np.nonzero(W)

    for t, s in zip(
        targets, sources
    ):

        ax.plot(
            [z[s].real, z[t].real],
            [z[s].imag, z[t].imag],

            color=(
                "#d97706"
                if INHIBITORY[s]
                else "#0d9488"
            ),

            alpha=0.15,
            linewidth=0.6
        )

    ax.scatter(
        z[EXCITATORY].real,
        z[EXCITATORY].imag,
        color="#0d9488",
        s=13,
        zorder=3
    )

    ax.scatter(
        z[INHIBITORY].real,
        z[INHIBITORY].imag,
        color="#d97706",
        s=13,
        zorder=3
    )

    ax.set_aspect("equal")
    ax.axis("off")


def plots(summary):

    seed = SEEDS[0]

    names = [
        "NEXUS",
        "FRACTA",
        *GEOMETRIES.keys()
    ]

    fig, axes = plt.subplots(
        2, 5,
        figsize=(20, 9)
    )

    for ax, name in zip(
        axes.flat, names
    ):

        with np.load(
            RESULTS / f"{name}_{seed}.npz",
            allow_pickle=False
        ) as data:

            draw_brain(
                ax,
                data["positions"],
                data["weights"],
                data["point_cloud"]
            )

        ax.set_title(name)

    fig.suptitle(
        "COMPLEXUS — Actual generated architectures"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "brain_architectures.png",
        dpi=200
    )

    plt.close(fig)

    # Geometry without synaptic connections.

    fig, axes = plt.subplots(
        1, 5,
        figsize=(20, 4)
    )

    for ax, name in zip(
        axes,
        MUTATION_GEOMETRIES
    ):

        with np.load(
            RESULTS / f"{name}_{seed}.npz",
            allow_pickle=False
        ) as data:

            pool = data["point_cloud"]
            z = data["positions"]

            ax.scatter(
                pool.real,
                pool.imag,
                s=1,
                color="#8b5cf6",
                alpha=0.3
            )

            ax.scatter(
                z.real,
                z.imag,
                s=15,
                color="#0d9488"
            )

        ax.set_title(name)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        RESULTS / "mathematical_patterns.png",
        dpi=220
    )

    plt.close(fig)

    # Actual adjacency matrices.

    fig, axes = plt.subplots(
        2, 5,
        figsize=(18, 8)
    )

    for ax, name in zip(
        axes.flat, names
    ):

        with np.load(
            RESULTS / f"{name}_{seed}.npz",
            allow_pickle=False
        ) as data:

            ax.imshow(
                data["weights"],
                cmap="RdBu_r",
                vmin=-0.30,
                vmax=0.30,
                interpolation="nearest"
            )

        ax.set_title(name)
        ax.set_xlabel("Source")
        ax.set_ylabel("Target")

    fig.tight_layout()

    fig.savefig(
        RESULTS / "connectivity_matrices.png",
        dpi=180
    )

    plt.close(fig)

    # Memory curves.

    plt.figure(figsize=(13, 8))

    delays = [
        int(lag * ref.STIMULUS_MS)
        for lag in LAGS
    ]

    for row in summary:

        plt.plot(
            delays,
            [
                100 * row[f"accuracy_{d}ms"]
                for d in delays
            ],
            marker="o",
            label=row["architecture"]
        )

    plt.axhline(
        25,
        color="gray",
        linestyle="--"
    )

    plt.xscale(
        "symlog", linthresh=20
    )

    plt.xticks(delays, delays)
    plt.xlabel("Delay (ms)")
    plt.ylabel("Decoding accuracy (%)")
    plt.ylim(0, 105)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "memory_curves.png",
        dpi=180
    )

    plt.close()

    # Multi-objective performance heatmap.

    metrics = [
        "primary_memory",
        "long_memory",
        "xor_accuracy",
        "noisy_memory",
        "lesion_memory"
    ]

    data = np.array([
        [100 * row[k] for k in metrics]
        for row in summary
    ])

    fig, ax = plt.subplots(
        figsize=(10, 11)
    )

    image = ax.imshow(
        data,
        cmap="viridis",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    for i in range(data.shape[0]):

        for j in range(data.shape[1]):

            ax.text(
                j, i,
                f"{data[i, j]:.1f}",
                ha="center",
                va="center",
                color="white"
                if data[i, j] < 65
                else "black"
            )

    ax.set_xticks(
        range(len(metrics)),
        metrics,
        rotation=30,
        ha="right"
    )

    ax.set_yticks(
        range(len(summary)),
        [r["architecture"] for r in summary]
    )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        RESULTS / "performance_heatmap.png",
        dpi=180
    )

    plt.close(fig)

    # Actual PHASE dynamics.

    names = [
        "PHASE_damped",
        "PHASE_active",
        "PHASE_nonrotating",
        "PHASE_uncoupled",
        "PHASE_hybrid",
        "PHASE_hybrid_shuffled"
    ]

    fig, axes = plt.subplots(
        len(names), 2,
        figsize=(13, 15)
    )

    for i, name in enumerate(names):

        with np.load(
            RESULTS / f"trace_{name}.npz",
            allow_pickle=False
        ) as data:

            driven = data["phase"]
            quiet = data["quiet_phase"]

        axes[i, 0].imshow(
            np.angle(driven[:150]).T,
            cmap="twilight",
            vmin=-np.pi,
            vmax=np.pi,
            aspect="auto"
        )

        for j in range(6):

            axes[i, 1].plot(
                np.arange(len(quiet)) * DT,
                quiet[:, j].real,
                linewidth=0.8
            )

        axes[i, 0].set_title(
            f"{name}: driven phase"
        )

        axes[i, 1].set_title(
            "Activity after input removal"
        )

        axes[i, 0].set_ylabel("Neuron")
        axes[i, 1].set_xlabel("Time (ms)")

    fig.tight_layout()

    fig.savefig(
        RESULTS / "phase_dynamics.png",
        dpi=180
    )

    plt.close(fig)

    # JULIA and HELIX mutation images.

    fig, axes = plt.subplots(
        5, 2,
        figsize=(10, 20)
    )

    for i, name in enumerate(
        MUTATION_GEOMETRIES
    ):

        with np.load(
            RESULTS / f"mutation_{name}.npz",
            allow_pickle=False
        ) as data:

            draw_brain(
                axes[i, 0],
                data["original_z"],
                data["original_W"]
            )

            draw_brain(
                axes[i, 1],
                data["mutated_z"],
                data["mutated_W"],
                data["mutated_pool"]
            )

        axes[i, 0].set_title(
            f"{name}: original"
        )

        axes[i, 1].set_title(
            f"{name}: parameter + 0.01"
        )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "generative_mutations.png",
        dpi=200
    )

    plt.close(fig)

    # Information diversity versus performance.

    plt.figure(figsize=(12, 8))

    for row in summary:

        x = row["effective_dimension"]
        y = 100 * row["primary_memory"]

        plt.scatter(x, y)

        plt.annotate(
            row["architecture"],
            (x, y),
            fontsize=7
        )

    plt.xlabel("Effective feature dimensionality")
    plt.ylabel("Primary memory accuracy (%)")
    plt.tight_layout()

    plt.savefig(
        RESULTS / "dimension_vs_memory.png",
        dpi=180
    )

    plt.close()


# ==========================================
# 18. REPRODUCIBILITY
# ==========================================

def save_config():

    config = {
        "experiment": "COMPLEXUS-0001",
        "seeds": SEEDS,
        "experiences": EXPERIENCES,
        "conditions": CONDITIONS,
        "neurons": N,
        "recurrent_connection_budget": 512,
        "dt_ms": DT,
        "stimulus_ms": ref.STIMULUS_MS,
        "train_length": ref.TRAIN_LENGTH,
        "test_length": ref.TEST_LENGTH,
        "washout": WASHOUT,
        "ridge": RIDGE,
        "lags": LAGS,
        "primary_delays": PRIMARY_DELAYS,
        "lif_tau_m_ms": 20,
        "lif_tau_s_ms": 20,
        "lif_refractory_ms": 5,
        "charge_normalization": CHARGE_SCALE,
        "swap_attempts": SWAP_ATTEMPTS,
        "geometry_conditions": GEOMETRIES,
        "noise_std_nA": NOISE_STD,
        "lesion_fraction": LESION_FRACTION,
        "quiet_steps": QUIET_STEPS,
        "mutation_delta": MUTATION,
        "julia_c": [
            JULIA_C.real,
            JULIA_C.imag
        ],
        "phase_mu_damped": -0.025,
        "phase_mu_active": 0.008,
        "phase_nonlinearity": 0.04,
        "phase_coupling": 0.025,
        "phase_input_gain": 0.035,
        "hybrid_modulation_nA": 0.025,
        "recurrent_plasticity": False
    }

    with open(
        Path(__file__).parent / "config.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)


# ==========================================
# 19. MAIN
# ==========================================

def main():

    start = time.perf_counter()

    print("\n=== COMPLEXUS VALIDATION ===")

    self_test()

    save_config()

    experiment()

    summary = summarize()

    pareto(summary)

    plots(summary)

    print(
        "\nTotal neural evaluations:",
        len(ROWS)
    )

    print(
        "Generative mutation tests:",
        len(MUTATIONS)
    )

    print(
        "Elapsed seconds:",
        time.perf_counter() - start
    )

    print("COMPLEXUS-0001 completed.")


if __name__ == "__main__":
    main()
