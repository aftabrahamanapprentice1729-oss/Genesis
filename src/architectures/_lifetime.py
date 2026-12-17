"""Extracted from experiments/EDEN-0005/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import time
import numpy as np
from src.environment.eden_life import EdenLife
from . import _navigation as nav

EPSILON = 0.20

class LifetimeADAM:

    VERSION = "0.5-PREDICTIVE-LIFE"

    def __init__(
        self,
        seed,
        mode="hybrid",
        initial_weights=None
    ):

        self.mode = mode

        self.agent = nav.PredictiveADAM(
            seed=seed,
            mode=mode,
            rule="expected"
        )

        self.base_features = (
            self.agent.W.shape[1]
        )

        # Three new physiological features.

        self.agent.W = np.zeros((
            4,
            self.base_features + 3
        ))

        if initial_weights is not None:

            initial_weights = np.asarray(
                initial_weights,
                dtype=float
            )

            assert (
                initial_weights.shape
                == self.agent.W.shape
            )

            self.agent.W[:] = initial_weights

        self.initial_weights = (
            self.agent.W.copy()
        )

        self.recent_food = 0.0

        # Reset electrical state once, at birth.

        self.agent.reset_episode()

    @property
    def W(self):

        return self.agent.W

    def features(self, observation, energy):

        # Exactly the same external sensory
        # representation used in EDEN-0004.

        external = self.agent.features(
            observation
        )

        fraction = np.clip(
            energy / 100.0,
            0.0,
            1.0
        )

        internal = 0.5 * np.array([
            fraction,
            float(fraction < 0.30),
            self.recent_food
        ])

        x = np.concatenate([
            external,
            internal
        ])

        assert x.shape == (self.W.shape[1],)

        assert np.all(np.isfinite(x))

        return x

    def act(self, features, rng):

        return self.agent.act(
            features,
            EPSILON,
            rng
        )

    def learn(
        self,
        x,
        action,
        reward,
        next_x,
        terminal
    ):

        return self.agent.learn(
            x,
            action,
            reward,
            next_x,
            terminal,
            EPSILON
        )
