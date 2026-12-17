"""Extracted from experiments/PREDICTION-0003/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
import argparse
import sys
import time
import csv
import json
import numpy as np
from . import _perception as p2

p1 = p2.p1

ch = p2.ch

N = 64

K = 5

RANDOM_EVENT = 0.20

ALIGNMENT = 0.80

CONTEXT_DISTANCE = 0.125

class BudgetExceeded(Exception):
    pass

class RuntimeBudget:

    def __init__(self, seconds):

        self.start = time.perf_counter()
        self.limit = seconds

    def elapsed(self):

        return time.perf_counter() - self.start

    def check(self):

        if self.elapsed() >= self.limit:

            raise BudgetExceeded(
                f"Runtime budget of "
                f"{self.limit}s reached."
            )

def bipolar(x):

    return np.where(
        x >= 0, 1, -1
    ).astype(np.int8)

def repeated_observations(
    patterns, noise, rng,
    persistent=False
):

    patterns = np.asarray(
        patterns, dtype=np.int8
    )

    shape = (len(patterns), K, N)

    if persistent:

        mask = (
            rng.random(
                (len(patterns), 1, N)
            ) < noise
        )

        mask = np.broadcast_to(
            mask, shape
        )

    else:

        mask = rng.random(shape) < noise

    return np.where(

        mask,

        -patterns[:, None, :],

        patterns[:, None, :]

    ).astype(np.int8)

def majority(observations):

    return bipolar(
        observations.sum(axis=1)
    )

def retrieve_batch(memory, cues):

    cues = np.asarray(
        cues, dtype=float
    )

    state = cues.copy()

    for _ in range(p1.RETRIEVAL_STEPS):

        state = bipolar(

            state @ memory.W.T

            + p1.CUE_GAIN * cues
        )

    return state

def alignment_batch(M, x):

    x = np.asarray(x, dtype=float)

    h = x @ M.T

    numerator = np.sum(
        x * h, axis=1
    )

    denominator = (

        np.linalg.norm(x, axis=1)

        * np.linalg.norm(h, axis=1)
    )

    return np.clip(

        numerator
        / np.maximum(denominator, 1e-12),

        -1.0, 1.0
    )

def gate(memory, cues, threshold):

    recalled = retrieve_batch(
        memory, cues
    )

    familiarity = alignment_batch(
        memory.W, recalled
    )

    distance = np.mean(
        recalled != cues, axis=1
    )

    accepted = (

        (familiarity >= ALIGNMENT)

        & (distance <= threshold)
    )

    forwarded = np.where(

        accepted[:, None],

        recalled,

        cues
    )

    return {

        "forwarded": forwarded,

        "accepted": accepted,

        "familiarity": familiarity,

        "distance": distance,

        "recalled": recalled
    }

def rate_encode(
    W, seed, encoder,
    observations, budget
):

    brain = ch.NativeNetwork(
        W, "RATE-S63", seed
    )

    count = len(observations)

    raw = np.empty(
        (count, K, N), dtype=float
    )

    for i in range(count):

        if i % 16 == 0:
            budget.check()

        for j in range(K):

            raw[i, j] = brain.observe(

                observations[i, j]

            )["raw"]

    # Apply the calibrated sensory
    # encoder to the entire array at once.

    flat = raw.reshape(-1, N)

    encoded = bipolar(

        encoder.features(flat)
        @ encoder.W
    )

    return (

        raw,

        encoded.reshape(count, K, N)
    )

def perception(
    W, seed, encoder, memory,
    observations, budget
):

    raw, encoded = rate_encode(

        W, seed, encoder,
        observations, budget
    )

    single = gate(

        memory,

        encoded[:, 0],

        p2.DISTANCE_THRESHOLD
    )

    accumulated = majority(encoded)

    context = gate(

        memory,

        accumulated,

        CONTEXT_DISTANCE
    )

    modes = {

        "raw":
            observations[:, 0].copy(),

        "single_gated":
            single["forwarded"],

        "majority":
            accumulated,

        "contextual":
            context["forwarded"]
    }

    return {

        "modes": modes,

        "single": single,

        "context": context,

        "raw_rate": raw[:, 0],

        "mean_rate": raw.mean(axis=1),

        "accumulated": accumulated
    }

def make_world(seed, count, changing):

    rng = np.random.default_rng(seed)

    # Three initial observations.
    ids = np.empty(count + 3, dtype=int)

    ids[:3] = rng.integers(
        0, 4, size=3
    )

    oracle = np.empty(count, dtype=int)

    change = count // 2

    for i in range(count):

        t = i + 3

        # Hidden nonlinear temporal rule:
        # next event depends on the most
        # recent and third-most recent event.

        expected = ids[t-1] ^ ids[t-3]

        if changing and i >= change:

            expected ^= 3

        oracle[i] = expected

        if rng.random() < RANDOM_EVENT:

            ids[t] = rng.integers(4)

        else:

            ids[t] = expected

    return ids, oracle

def neural_features(
    W, seed, forwarded, budget, cache
):

    # Identical ordered input streams
    # produce identical frozen trajectories.

    key = (
        forwarded.shape,
        forwarded.tobytes()
    )

    if key in cache:

        return cache[key], True

    chronos = ch.ControlledNetwork(

        W, "ROT-M128", seed
    )

    equinox = ch.NativeNetwork(

        W, "EQUINOX-S63", seed
    )

    count = len(forwarded)

    X = np.empty(
        (count, 256), dtype=float
    )

    for i, pattern in enumerate(forwarded):

        if i % 16 == 0:
            budget.check()

        X[i, :128] = chronos.observe(

            pattern

        )["state"]

        X[i, 128:] = equinox.observe(

            pattern

        )["raw"]

    assert np.all(np.isfinite(X))

    cache[key] = X

    return X, False

def history_features(ids):

    # Privileged diagnostic baseline:
    # receives exact observed symbol identities,
    # but NEVER the next outcome.

    a = np.eye(4)[ids[2:-1]]
    b = np.eye(4)[ids[:-3]]

    interactions = (

        a[:, :, None]
        * b[:, None, :]

    ).reshape(len(a), 16)

    return np.column_stack((
        a, b, interactions
    ))
