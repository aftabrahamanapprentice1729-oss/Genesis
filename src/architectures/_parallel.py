"""Extracted from experiments/PREDICTION-0001/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
from itertools import combinations
import sys
import time
import csv
import json
import numpy as np
from . import chronos as ch

N = 64

RIDGE = 0.05

ALPHA = 0.20

MATCH_TOLERANCE = 0.125

RETRIEVAL_STEPS = 4

CUE_GAIN = 0.35

MEMORY_INFO = []

def bipolar(x):

    return np.where(x >= 0, 1.0, -1.0)

def make_patterns(seed):

    rng = np.random.default_rng(seed)

    while True:

        patterns = np.asarray([

            rng.permutation(
                np.repeat([-1, 1], N // 2)
            )

            for _ in range(4)

        ], dtype=np.int8)

        distances = [

            np.mean(patterns[i] != patterns[j])

            for i, j in combinations(range(4), 2)
        ]

        if min(distances) >= 0.35:

            return patterns

class RateEncoder:

    def __init__(self, W, seed):

        rng = np.random.default_rng(seed + 31000)

        patterns = rng.choice(
            [-1, 1], size=(256, N)
        )

        brain = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

        X = np.asarray([

            brain.observe(p)["raw"]

            for p in patterns
        ])

        assert X.shape == (256, N)

        train = X[:192]
        target = patterns[:192]

        self.mean = train.mean(axis=0)

        self.std = np.where(
            train.std(axis=0) > 1e-8,
            train.std(axis=0),
            1.0
        )

        Z = self.features(train)

        regularizer = np.eye(N + 1) * 0.001
        regularizer[-1, -1] = 0

        self.W = np.linalg.solve(

            Z.T @ Z / len(Z) + regularizer,

            Z.T @ target / len(Z)
        )

        prediction = bipolar(
            self.features(X[192:]) @ self.W
        )

        self.validation_accuracy = float(
            np.mean(prediction == patterns[192:])
        )

    def features(self, x):

        x = np.atleast_2d(x)

        Z = (x - self.mean) / self.std

        return np.column_stack((
            Z, np.ones(len(Z))
        ))

    def encode(self, raw):

        return bipolar(
            self.features(raw) @ self.W
        )[0]

class AssociativeMemory:

    def __init__(self):

        self.W = np.zeros((N, N))

        self.traces = []
        self.counts = []
        self.consolidated = []

        self.previous = None
        self.writes = 0

    def storkey(self, pattern):

        p = np.asarray(pattern, dtype=float)

        h = self.W @ p

        # H[i,j] excludes the influence
        # of neuron j from neuron i's field.

        H = (
            h[:, None]
            - self.W * p[None, :]
        )

        update = (

            np.outer(p, p)

            - p[:, None] * H.T

            - H * p[None, :]

        ) / N

        np.fill_diagonal(update, 0)

        self.W += update

        self.W = (
            self.W + self.W.T
        ) / 2

        np.fill_diagonal(self.W, 0)

        assert np.all(np.isfinite(self.W))

        self.writes += 1

    def observe(self, pattern):

        if self.traces:

            distance = np.mean(

                np.asarray(self.traces)
                != pattern,

                axis=1
            )

            index = int(np.argmin(distance))

            if distance[index] > MATCH_TOLERANCE:

                index = len(self.traces)

        else:

            index = 0

        if index == len(self.traces):

            # Bounded temporary storage.

            if len(self.traces) >= 32:
                return

            self.traces.append(pattern.copy())
            self.counts.append(0)
            self.consolidated.append(False)

        # Repeated observations of the same
        # ongoing encounter are not new episodes.

        if index == self.previous:
            return

        self.previous = index

        self.counts[index] += 1

        if (

            self.counts[index] >= 2

            and not self.consolidated[index]
        ):

            self.storkey(self.traces[index])

            self.consolidated[index] = True

    def recall(self, pattern):

        state = pattern.copy()

        # Synchronous bounded retrieval.
        # The sensory cue remains a soft anchor.

        for _ in range(RETRIEVAL_STEPS):

            state = bipolar(

                self.W @ state
                + CUE_GAIN * pattern
            )

        return state

def familiarization_stream(patterns, seed):

    rng = np.random.default_rng(
        seed + 32000
    )

    order = np.concatenate([

        rng.permutation(4)

        for _ in range(8)
    ])

    return patterns[order]

def prepare_memory(W, seed, patterns):

    encoder = RateEncoder(W, seed)

    brain = ch.NativeNetwork(
        W, "RATE-S63", seed
    )

    memory = AssociativeMemory()

    familiar = familiarization_stream(
        patterns, seed
    )

    for p in familiar:

        raw = brain.observe(p)["raw"]

        memory.observe(
            encoder.encode(raw)
        )

    diagnostics = {
        "seed": seed,
        "calibration_accuracy":
            encoder.validation_accuracy,
        "temporary_traces": len(memory.traces),
        "consolidation_writes": memory.writes,
        "max_absolute_weight":
            float(np.abs(memory.W).max())
    }

    MEMORY_INFO.append(diagnostics)

    print(
        "RATE memory:", diagnostics,
        flush=True
    )

    # A failed encoder would invalidate
    # interpretation of associative retrieval.

    assert encoder.validation_accuracy >= 0.95, (
        "RATE calibration below 95%; "
        "inspect encoding before proceeding."
    )

    return encoder, memory, familiar

class Trinity:

    def __init__(self, W, seed, encoder, memory):

        # CHRONOS is the unchanged ROT-M128.

        self.chronos = ch.ControlledNetwork(
            W, "ROT-M128", seed
        )

        self.equinox = ch.NativeNetwork(
            W, "EQUINOX-S63", seed
        )

        self.rate = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

        self.encoder = encoder
        self.memory = memory

        self.elapsed = defaultdict(float)
        self.observations = 0

    def observe(self, pattern):

        start = time.perf_counter()

        C = self.chronos.observe(
            pattern
        )["state"]

        self.elapsed["CHRONOS"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        E = self.equinox.observe(
            pattern
        )["raw"]

        self.elapsed["EQUINOX"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        raw = self.rate.observe(
            pattern
        )["raw"]

        encoded = self.encoder.encode(raw)

        self.elapsed["RATE_encoding"] += (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        retrieved = self.memory.recall(
            encoded
        )

        self.elapsed["RATE_retrieval"] += (
            time.perf_counter() - start
        )

        # Same RATE features, with and
        # without associative reconstruction.

        R = np.concatenate((raw, retrieved))

        R0 = np.concatenate((raw, encoded))

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (128,)
        assert R0.shape == (128,)

        self.observations += 1

        result = {
            "C": C,
            "E": E,
            "R": R,
            "R0": R0
        }

        for x in result.values():

            assert np.all(np.isfinite(x))

        return result

class Fusion:

    def __init__(self, X, budget, seed):

        self.mean = X.mean(axis=0)

        self.std = np.where(

            X.std(axis=0) > 1e-8,

            X.std(axis=0),

            1.0
        )

        self.projection = None

        if budget != "full":

            if X.shape[1] > int(budget):

                rng = np.random.default_rng(seed)

                A = rng.normal(
                    size=(X.shape[1], int(budget))
                )

                self.projection, _ = np.linalg.qr(
                    A, mode="reduced"
                )

    def transform(self, X):

        Z = np.clip(

            (X - self.mean) / self.std,

            -8.0, 8.0
        )

        if self.projection is not None:

            Z = Z @ self.projection

        return np.column_stack((
            Z, np.ones(len(Z))
        ))

class Predictor:

    def __init__(self, X, y):

        Y = np.eye(4)[y]

        reg = np.eye(X.shape[1]) * RIDGE

        reg[-1, -1] = 0

        self.W = np.linalg.solve(

            X.T @ X / len(X) + reg,

            X.T @ Y / len(X)
        )

    def predict(self, x):

        scores = x @ self.W

        return int(scores.argmax()), scores

    def learn(self, x, target, scores):

        error = (
            np.eye(4)[target] - scores
        )

        denominator = max(
            1.0, float(x @ x)
        )

        self.W += (

            ALPHA

            * np.outer(x, error)

            / denominator
        )

        assert np.all(np.isfinite(self.W))
