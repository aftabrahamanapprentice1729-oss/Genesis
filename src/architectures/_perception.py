"""Extracted from experiments/PREDICTION-0002/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from collections import defaultdict
import sys
import csv
import json
import time
import numpy as np
from . import _parallel as p1

ch = p1.ch

ALIGNMENT_THRESHOLD = 0.80

DISTANCE_THRESHOLD = 0.30

RLS_FORGETTING = 0.98

RLS_RESET_SCALE = 1.0

ERROR_EMA_RATE = 0.15

ERROR_THRESHOLD = 0.30

RESET_COOLDOWN = 30

def alignment(M, a):

    h = M @ a

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(h)
    )

    if denominator < 1e-12:
        return 0.0

    return float(np.clip(
        np.dot(a, h) / denominator,
        -1.0, 1.0
    ))

def gated_reconstruction(memory, encoded):

    reconstructed = memory.recall(encoded)

    familiarity = alignment(
        memory.W, reconstructed
    )

    distance = float(
        np.mean(reconstructed != encoded)
    )

    accepted = (
        familiarity >= ALIGNMENT_THRESHOLD
        and distance <= DISTANCE_THRESHOLD
    )

    return (
        reconstructed,
        accepted,
        familiarity,
        distance
    )

def nearest_template(encoded, templates):

    templates = np.asarray(templates)

    if len(templates) == 0:
        return encoded.copy()

    distance = np.mean(
        templates != encoded,
        axis=1
    )

    candidates = np.flatnonzero(
        distance == distance.min()
    )

    # Preserve the observation in case
    # of an ambiguous nearest match.

    if len(candidates) != 1:
        return encoded.copy()

    return templates[candidates[0]].copy()

class TrinityV2:

    def __init__(
        self, W, seed,
        encoder, memory, mode
    ):

        self.mode = mode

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

        self.elapsed = 0.0

        # Template control uses only patterns
        # actually acquired during familiarization.

        self.templates = [
            trace.copy()
            for trace, stored in zip(
                memory.traces,
                memory.consolidated
            )
            if stored
        ]

    def observe(self, pattern, oracle=None):

        start = time.perf_counter()

        raw = self.rate.observe(
            pattern
        )["raw"]

        encoded = self.encoder.encode(raw)

        (
            retrieved,
            accepted,
            familiarity,
            distance
        ) = gated_reconstruction(
            self.memory, encoded
        )

        if self.mode == "parallel":

            forwarded = pattern.copy()

        elif self.mode == "serial":

            forwarded = retrieved.copy()

        elif self.mode == "gated":

            forwarded = (
                retrieved.copy()
                if accepted
                else pattern.copy()
            )

        elif self.mode == "template":

            forwarded = nearest_template(
                encoded, self.templates
            )

        elif self.mode == "oracle":

            assert oracle is not None

            forwarded = oracle.copy()

        else:

            raise ValueError(self.mode)

        C = self.chronos.observe(
            forwarded
        )["state"]

        E = self.equinox.observe(
            forwarded
        )["raw"]

        R = np.concatenate((
            raw, retrieved
        ))

        self.elapsed += (
            time.perf_counter() - start
        )

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (128,)

        return {

            "C": C,
            "E": E,
            "R": R,

            "encoded": encoded,
            "retrieved": retrieved,
            "forwarded": forwarded,

            "accepted": accepted,
            "familiarity": familiarity,
            "distance": distance
        }

class OnlinePredictor:

    def __init__(self, X, y, policy):

        initial = p1.Predictor(X, y)

        self.W = initial.W.copy()
        self.policy = policy

        self.error_ema = 0.0
        self.cooldown = 0
        self.resets = 0

        # Use the covariance corresponding
        # to the original ridge-trained solution.

        reg = np.eye(X.shape[1]) * p1.RIDGE
        reg[-1, -1] = 0.0

        A = (
            X.T @ X
            + len(X) * reg
        )

        self.P = np.linalg.inv(A)

    def predict(self, x):

        scores = x @ self.W

        return (
            int(scores.argmax()),
            scores
        )

    def learn(self, x, target, scores):

        error = (
            np.eye(4)[target]
            - scores
        )

        loss = float(np.mean(error ** 2))

        self.error_ema = (

            (1 - ERROR_EMA_RATE)
            * self.error_ema

            + ERROR_EMA_RATE * loss
        )

        reset = False

        if self.policy == "frozen":

            return reset

        if self.policy in (
            "nlms_original",
            "nlms_fast"
        ):

            alpha = (
                0.20
                if self.policy == "nlms_original"
                else 1.00
            )

            self.W += (

                alpha
                * np.outer(x, error)
                / max(1.0, float(x @ x))
            )

        elif self.policy in (
            "rls",
            "rls_triggered"
        ):

            if self.cooldown > 0:

                self.cooldown -= 1

            if (

                self.policy == "rls_triggered"

                and self.error_ema
                > ERROR_THRESHOLD

                and self.cooldown == 0
            ):

                # Reduce confidence in older
                # covariance estimates without
                # erasing the predictive weights.

                self.P = (

                    np.eye(len(x))
                    * RLS_RESET_SCALE
                )

                self.cooldown = RESET_COOLDOWN
                self.error_ema = 0.0

                self.resets += 1
                reset = True

            Px = self.P @ x

            denominator = (

                RLS_FORGETTING
                + float(x @ Px)
            )

            assert denominator > 0

            gain = Px / denominator

            self.W += np.outer(
                gain, error
            )

            self.P = (

                self.P
                - np.outer(gain, Px)

            ) / RLS_FORGETTING

            # Limit floating-point asymmetry.
            self.P = (
                self.P + self.P.T
            ) / 2

        else:

            raise ValueError(self.policy)

        assert np.all(np.isfinite(self.W))
        assert np.all(np.isfinite(self.P))

        return reset
