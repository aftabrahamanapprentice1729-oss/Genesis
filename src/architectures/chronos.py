"""Extracted from experiments/CHIMERA-0002/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
import sys
import csv
import json
import time
import numpy as np
from . import equinox_s as m3

m2 = m3.m2

m1 = m3.m1

c2 = m3.c2

N = 64

DT = 1.0

WINDOW = 20

class ControlledNetwork:

    def __init__(self, W, name, seed):

        self.channels = (
            1 if name == "RATE64" else 2
        )

        self.x = np.zeros(
            (N, self.channels),
            dtype=np.float64
        )

        norm = np.maximum(
            np.abs(W).sum(axis=1),
            1e-12
        )

        self.C = W / norm[:, None]

        self.gain = (
            0.0
            if name.endswith("uncoupled")
            else 0.60
        )

        rng = np.random.default_rng(
            seed + 40000
        )

        self.permutation = rng.permutation(N)

        if name in ("RATE64", "RATE128"):

            self.tau = np.full(
                self.x.shape, 40.0
            )

        else:

            values = np.geomspace(
                10.0, 320.0, self.x.size
            )

            self.tau = rng.permutation(
                values
            ).reshape(self.x.shape)

        # Exact isolated leak coefficients.
        self.decay = np.exp(
            -DT / self.tau
        )

        # Frequency in radians per millisecond.
        freq = rng.permutation(
            np.linspace(4.0, 24.0, N)
        )

        self.omega = (
            2 * np.pi * freq / 1000.0
        )

        self.rotation = name == "ROT-M128"

        self.cos = np.cos(
            self.omega * DT
        )

        self.sin = np.sin(
            self.omega * DT
        )

    def observe(self, pattern):

        u = (
            np.zeros(N)
            if pattern is None
            else np.asarray(
                pattern, dtype=float
            )
        )

        if self.channels == 1:

            drive = u[:, None]

        else:

            # Equal total input squared norm
            # for one-channel and two-channel
            # systems.

            drive = np.column_stack((
                u,
                u[self.permutation]
            )) / np.sqrt(2)

        for _ in range(WINDOW):

            target = (
                drive
                + self.gain
                * (self.C @ np.tanh(self.x))
            )

            self.x = (
                self.decay * self.x

                + (1 - self.decay)
                * target
            )

            # Exact two-dimensional rotation.
            # ROT-M and RATE-M otherwise share
            # identical parameters.

            if self.rotation:

                a = self.x[:, 0].copy()
                b = self.x[:, 1].copy()

                self.x[:, 0] = (
                    a * self.cos
                    - b * self.sin
                )

                self.x[:, 1] = (
                    a * self.sin
                    + b * self.cos
                )

        return {
            "state": self.x.ravel().copy()
        }

def flatten_features(value):

    if isinstance(value, dict):

        return np.concatenate([
            flatten_features(value[k])
            for k in sorted(value)
        ])

    if isinstance(value, (tuple, list)):

        return np.concatenate([
            flatten_features(v)
            for v in value
        ])

    a = np.asarray(value)

    if np.iscomplexobj(a):

        return np.concatenate((
            a.real.ravel(),
            a.imag.ravel()
        )).astype(float)

    return a.ravel().astype(float)

class NativeNetwork:

    def __init__(self, W, name, seed):

        architecture, _ = m3.SYSTEMS[name]

        self.name = name

        self.brain = m2.make_brain(
            W,
            architecture,
            seed + 20000,
            batch=1,
            dt=DT
        )

        self.state_name = None

        self.candidates = (
            (
                "z", "Z",
                "state", "x",
                "activity"
            )

            if name == "EQUINOX-S63"

            else (
                "r", "R",
                "x", "state",
                "rate", "rates",
                "activity", "v", "V"
            )
        )

        self.initial = {}

        for key in self.candidates:

            value = getattr(
                self.brain, key, None
            )

            if isinstance(value, np.ndarray):

                self.initial[key] = value.copy()

        self.inspected = False

    def find_state(self):

        for key in self.candidates:

            value = getattr(
                self.brain, key, None
            )

            if not isinstance(
                value, np.ndarray
            ):

                continue

            if key not in self.initial:

                continue

            if not np.issubdtype(
                value.dtype, np.number
            ):

                continue

            if value.size not in (N, 2 * N):

                continue

            if np.array_equal(
                value, self.initial[key]
            ):

                continue

            if self.name == "EQUINOX-S63":

                valid = (
                    np.iscomplexobj(value)
                    or value.size == 2 * N
                )

            else:

                valid = (
                    not np.iscomplexobj(value)
                )

            if valid:

                self.state_name = key

                return

    def observe(self, pattern):

        if pattern is None:

            current = np.zeros((1, N))

        else:

            current = m1.sensory_current(
                np.asarray(pattern)[None, :]
            )

        features = m1.window(
            self.brain, current
        )

        output = {
            "window": flatten_features(features)
        }

        if not self.inspected:

            self.find_state()
            self.inspected = True

        if self.state_name is not None:

            state = getattr(
                self.brain,
                self.state_name
            )

            output["raw"] = flatten_features(
                state
            ).copy()

        return output


def Chronos(W, seed):
    """Exact ROT-M128 constructor (public architecture name)."""
    return ControlledNetwork(W, "ROT-M128", seed)
