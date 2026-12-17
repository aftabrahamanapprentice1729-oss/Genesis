"""Extracted from experiments/COMPLEXUS-0001/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import json
import time
import numpy as np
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
from . import _multiscale as old

ref = old.ref

fractal2 = old.previous

DT = float(ref.DT)

WASHOUT = 32

LAGS = [0, 1, 2, 4, 8, 16, 32]

SWAP_ATTEMPTS = 6000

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
