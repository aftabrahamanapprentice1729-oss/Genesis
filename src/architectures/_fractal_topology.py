"""Extracted from experiments/GEN-FRACTAL-0002/experiment.py; numerical definitions preserved.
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
    NEURONS,
    EXCITATORY,
    INHIBITORY,
    coordinates,
    fractal_adjacency,
    strongly_connected,
    validate,
    build
)
from . import _fractal_reference as ref

OLD_SEEDS = [42, 43, 44, 45, 46]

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
