"""Extracted from experiments/GEN-FRACTAL-0003/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from contextlib import contextmanager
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
    validate,
    build
)
from . import _fractal_topology as previous

ref = previous.ref

ORIGINAL_FACTORY = ref.make_network

DT = ref.DT

REFERENCE_TAU = 10.0

TIMESCALES = [5.0, 10.0, 20.0]

SCALE = previous.SCALE_MATRIX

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
