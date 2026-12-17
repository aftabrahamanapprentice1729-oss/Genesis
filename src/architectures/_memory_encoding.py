"""Extracted from experiments/MEMORIA-0001/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import json
import time
import numpy as np
from . import equinox as c2

N = 64

ARCHITECTURES = {
    "NEXUS": "NEXUS",
    "EQUINOX": "PHASE_mean",
    "PHASE_active": "PHASE_active_uncoupled"
}

DT = 1.0

INTERVALS = 5

RECALL_CYCLES = 5

RELEASE_CYCLES = 3

LOW = 0.08

HIGH = 0.36

MID = (LOW + HIGH) / 2

HALF_RANGE = (HIGH - LOW) / 2

MEMORY_GAIN = 0.28

def pattern_pool(seed, count):

    rng = np.random.default_rng(seed)

    patterns = []
    used = set()

    while len(patterns) < count:

        p = np.ones(N)

        p[rng.choice(
            N, N // 2, replace=False
        )] = -1

        key = tuple(p)

        inverse = tuple(-p)

        # Avoid duplicates and exact complements.

        if key in used or inverse in used:
            continue

        used.add(key)
        patterns.append(p)

    return np.asarray(patterns)

def sensory_current(patterns):

    return MID + HALF_RANGE * patterns

def make_brain(
    W, architecture, frequency_seed,
    batch, dt=DT
):

    return c2.Brain(
        W,
        ARCHITECTURES[architecture],
        frequency_seed,
        dt=dt,
        batch=batch
    )

def window(brain, current):

    """
    Average local neural responses over
    a fixed 100 ms observation window.

    LIF:
        spike count and membrane potential

    Oscillator:
        real and imaginary state
    """

    result = np.zeros(
        (brain.batch, 2 * N)
    )

    for _ in range(INTERVALS):

        result += brain.interval(
            current
        )

    result /= INTERVALS

    features = np.stack(
        [
            result[:, :N],
            result[:, N:]
        ],
        axis=-1
    )

    assert features.shape == (
        brain.batch, N, 2
    )

    return features

def expose(
    W, architecture, frequency_seed,
    patterns, dt=DT
):

    brain = make_brain(
        W,
        architecture,
        frequency_seed,
        len(patterns),
        dt
    )

    current = sensory_current(patterns)

    # Each batch element is an independent,
    # initially reset neural system.

    window(brain, current)

    return window(brain, current)

def calibrate(
    W, architecture, frequency_seed,
    patterns, dt=DT
):

    X = expose(
        W,
        architecture,
        frequency_seed,
        patterns["calibration"],
        dt
    )

    P = patterns["calibration"]

    scale = X.std(axis=0)

    scale = np.where(
        scale > 1e-6,
        scale,
        1.0
    )

    X = X / scale

    positive = np.empty((N, 2))
    negative = np.empty((N, 2))

    for i in range(N):

        positive[i] = X[
            P[:, i] == 1, i
        ].mean(axis=0)

        negative[i] = X[
            P[:, i] == -1, i
        ].mean(axis=0)

    center = (
        positive + negative
    ) / 2

    difference = positive - negative

    direction = (
        2 * difference
        / np.maximum(
            np.sum(
                difference ** 2,
                axis=1,
                keepdims=True
            ),
            1e-8
        )
    )

    return {
        "scale": scale,
        "center": center,
        "direction": direction
    }

def activity_code(features, calibration):

    X = (
        features / calibration["scale"]
        - calibration["center"]
    )

    response = np.sum(
        X * calibration["direction"],
        axis=-1
    )

    return np.clip(
        response, -1.0, 1.0
    )

def bipolar(x):

    return np.where(
        x >= 0, 1.0, -1.0
    )

class AssociativeMemory:

    def __init__(self, mask):

        self.mask = mask.copy()

        self.M = np.zeros(
            (N, N),
            dtype=float
        )

        self.degree = np.maximum(
            mask.sum(axis=1),
            1
        )

        self.experiences = 0

    def learn(self, activity):

        a = bipolar(activity)

        update = (
            np.outer(a, a)
            / self.degree[:, None]
        )

        self.M += (
            update * self.mask
        )

        np.fill_diagonal(
            self.M, 0
        )

        self.experiences += 1

        assert np.all(
            np.isfinite(self.M)
        )

        assert not np.any(
            self.M[~self.mask]
        )

    def feedback(self, activity):

        field = activity @ self.M.T

        return (
            MEMORY_GAIN
            * np.tanh(field)
        )
