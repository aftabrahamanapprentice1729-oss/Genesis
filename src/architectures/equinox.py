"""Extracted from experiments/COMPLEXUS-0002/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import json
import time
import numpy as np
from . import _complex_geometry as old

ref = old.ref

N = old.N

IDS = np.arange(N)

DT = 1.0

STIMULUS_MS = 20

MU_ACTIVE = 0.008

MU_DAMPED = -0.025

BETA = 0.04

COUPLING = 0.025

OSC_TO_LIF = 0.10

LIF_TO_OSC = 0.025

SPIKE_TRACE_TAU = 20.0

DENOMINATOR = (
    6 * abs(ref.E_WEIGHT)
    + 2 * abs(ref.I_WEIGHT)
)

REFERENCE_CHARGE = (
    1.0 / -np.expm1(-1.0 / 10.0)
)

def condition(
    kind="oscillator",
    mu=MU_DAMPED,
    ratio=None,
    beta=BETA,
    coupled=True,
    rotate=True,
    cross=False
):

    return dict(
        kind=kind,
        mu=mu,
        ratio=ratio,
        beta=beta,
        coupled=coupled,
        rotate=rotate,
        cross=cross
    )

SPECS = {

    "NEXUS":
        condition(kind="lif"),

    "PHASE_damped":
        condition(mu=-0.025),

    "PHASE_weak_damped":
        condition(mu=-0.0125),

    "PHASE_near_zero":
        condition(mu=-0.004),

    "PHASE_zero":
        condition(mu=0.0),

    "PHASE_weak_active":
        condition(mu=0.004),

    "PHASE_active":
        condition(mu=0.008),

    "CHIMERA_25":
        condition(ratio=0.25),

    "CHIMERA_50":
        condition(ratio=0.50),

    "CHIMERA_75":
        condition(ratio=0.75),

    "PHASE_mean":
        condition(
            mu=(MU_ACTIVE + MU_DAMPED) / 2
        ),

    "PHASE_damped_uncoupled":
        condition(coupled=False),

    "PHASE_active_uncoupled":
        condition(
            mu=MU_ACTIVE,
            coupled=False
        ),

    "CHIMERA_uncoupled":
        condition(
            ratio=0.50,
            coupled=False
        ),

    "LINEAR_coupled":
        condition(beta=0.0),

    "LINEAR_uncoupled":
        condition(
            beta=0.0,
            coupled=False
        ),

    "PHASE_nonrotating":
        condition(rotate=False),

    "CHIMERA_X_parallel":
        condition(
            kind="hybrid",
            ratio=0.50,
            cross=False
        ),

    "CHIMERA_X_linked":
        condition(
            kind="hybrid",
            ratio=0.50,
            cross=True
        )
}

def balanced_subset(ids, fraction, seed):

    rng = np.random.default_rng(seed)

    selected = []

    for mask in (
        old.EXCITATORY,
        old.INHIBITORY
    ):

        group = ids[mask[ids]]

        count = round(
            fraction * len(group)
        )

        selected.extend(
            rng.permutation(group)[:count]
        )

    return np.sort(
        np.asarray(selected, dtype=int)
    )

def population(name, frequency_seed):

    cfg = SPECS[name]

    if cfg["kind"] == "lif":

        lif_ids = IDS.copy()
        osc_ids = np.empty(0, dtype=int)

    elif cfg["kind"] == "hybrid":

        osc_ids = balanced_subset(
            IDS,
            0.50,
            frequency_seed + 80000
        )

        lif_ids = np.setdiff1d(
            IDS, osc_ids
        )

    else:

        osc_ids = IDS.copy()
        lif_ids = np.empty(0, dtype=int)

    mu = np.full(
        len(osc_ids),
        cfg["mu"],
        dtype=float
    )

    if cfg["ratio"] is not None:

        active_ids = balanced_subset(
            osc_ids,
            cfg["ratio"],
            frequency_seed + 90000
        )

        mu[:] = MU_DAMPED

        mu[
            np.isin(osc_ids, active_ids)
        ] = MU_ACTIVE

    assert len(lif_ids) + len(osc_ids) == N

    return lif_ids, osc_ids, mu

def build_reference(seed):

    W, xy, _ = old.build(

        seed,

        "random",

        ref.E_WEIGHT,

        ref.I_WEIGHT
    )

    old.validate(W != 0)

    return W, xy

class Brain:

    def __init__(
        self,
        W,
        name,
        frequency_seed,
        dt=DT,
        batch=1
    ):

        self.name = name
        self.cfg = SPECS[name]
        self.dt = float(dt)

        self.steps = round(
            STIMULUS_MS / self.dt
        )

        assert np.isclose(
            self.steps * self.dt,
            STIMULUS_MS
        )

        self.l, self.o, self.mu = (
            population(
                name, frequency_seed
            )
        )

        nl = len(self.l)
        no = len(self.o)

        self.V = np.full(
            (batch, nl), -70.0
        )

        self.J = np.zeros(
            (batch, nl)
        )

        self.remaining = np.zeros(
            (batch, nl)
        )

        self.z = np.zeros(
            (batch, no),
            dtype=complex
        )

        self.q = np.zeros(
            (batch, nl)
        )

        omega, orientation, _ = (
            old.phase_parameters(
                frequency_seed
            )
        )

        if not self.cfg["rotate"]:
            omega[:] = 0

        self.rotation = np.exp(
            1j * omega[self.o] * self.dt
        )

        self.orientation = orientation[
            self.o
        ]

        self.syn_decay = np.exp(
            -self.dt / 20.0
        )

        # Charge normalization across dt.

        scale = (
            REFERENCE_CHARGE
            * -np.expm1(-self.dt / 20.0)
            / self.dt
        )

        self.Wll = (

            W[np.ix_(self.l, self.l)]

            * scale
        )

        K = W / DENOMINATOR

        self.Koo = (
            K[np.ix_(self.o, self.o)]
            .astype(complex)
        )

        if not self.cfg["coupled"]:
            self.Koo[:] = 0

        # L = LIF population
        # O = oscillator population
        #
        # Rows are target neurons.
        # Columns are source neurons.

        self.Klo = K[
            np.ix_(self.l, self.o)
        ]

        self.Kol = K[
            np.ix_(self.o, self.l)
        ]

        self.trace_decay = np.exp(
            -self.dt / SPIKE_TRACE_TAU
        )

        self.batch = batch

    def step(self, current):

        cfg = self.cfg
        dt = self.dt

        # Use previous states for both
        # cross-population pathways.

        if len(self.l):

            lif_current = current[
                :, self.l
            ].copy()

            if cfg["cross"]:

                lif_current += (

                    OSC_TO_LIF

                    * (
                        self.z.real
                        @ self.Klo.T
                    )
                )

        if len(self.o):

            drive = (

                0.035
                * current[:, self.o]
                / 0.28
                * self.orientation
            )

            if cfg["cross"]:

                drive += (

                    LIF_TO_OSC

                    * (self.q @ self.Kol.T)

                    * self.orientation
                )

            change = (

                (
                    self.mu
                    - cfg["beta"]
                    * np.abs(self.z) ** 2
                )

                * self.z

                + COUPLING
                * (self.z @ self.Koo.T)

                + drive
            )

            self.z = (

                self.z + dt * change

            ) * self.rotation

        spikes = np.zeros(
            self.V.shape,
            dtype=bool
        )

        if len(self.l):

            active = (
                self.remaining <= 1e-10
            )

            dv = (

                dt / 20.0

                * (
                    -(self.V + 70.0)

                    + 100.0
                    * (
                        lif_current
                        + self.J
                    )
                )
            )

            self.V[active] += dv[active]

            self.V[~active] = -70.0

            spikes = (

                active

                & (self.V >= -55.0)
            )

            self.remaining = np.maximum(

                self.remaining - dt,

                0.0
            )

            self.V[spikes] = -70.0

            self.remaining[spikes] = 5.0

            self.J = (

                self.syn_decay * self.J

                + spikes @ self.Wll.T
            )

            if cfg["cross"]:

                self.q = (

                    self.trace_decay * self.q

                    + (
                        1 - self.trace_decay
                    )

                    * (20.0 / dt)

                    * spikes
                )

        return spikes

    def interval(self, current):

        counts = np.zeros(
            self.V.shape
        )

        for _ in range(self.steps):

            counts += self.step(current)

        # Equal 128 accessible features
        # across all architectures.

        features = np.zeros(
            (self.batch, 2 * N)
        )

        features[:, self.l] = counts

        features[:, N + self.l] = (
            (self.V + 70.0) / 15.0
        )

        features[:, self.o] = self.z.real

        features[:, N + self.o] = self.z.imag

        if not np.all(
            np.isfinite(features)
        ):

            raise FloatingPointError(
                f"Non-finite features: {self.name}"
            )

        return features

    def snapshot(self):

        return tuple(

            a.copy()

            for a in (
                self.V,
                self.J,
                self.remaining,
                self.z,
                self.q
            )
        )

    def restore_branches(
        self,
        snapshots
    ):

        arrays = []

        for k in range(5):

            combined = np.concatenate(
                [
                    state[k]
                    for state in snapshots
                ],
                axis=0
            )

            arrays.append(

                np.repeat(
                    combined, 4, axis=0
                )
            )

        (
            self.V,
            self.J,
            self.remaining,
            self.z,
            self.q
        ) = arrays

        self.batch = len(snapshots) * 4

    def state_size(self):

        # Count dynamic real scalar states.
        # Complex z counts as two scalars.
        #
        # q participates only in linked hybrids.

        return (

            3 * len(self.l)

            + 2 * len(self.o)

            + (
                len(self.l)
                if self.cfg["cross"]
                else 0
            )
        )

    def edge_count(self):

        total = (

            np.count_nonzero(self.Wll)

            + np.count_nonzero(self.Koo)
        )

        if self.cfg["cross"]:

            total += (

                np.count_nonzero(self.Klo)

                + np.count_nonzero(self.Kol)
            )

        return int(total)


def Equinox(W, frequency_seed, dt=DT, batch=1):
    """Exact PHASE_mean population."""
    return Brain(W, "PHASE_mean", frequency_seed, dt=dt, batch=batch)
