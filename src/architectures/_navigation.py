"""Extracted from experiments/EDEN-0004/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import time
import numpy as np
from src.environment.eden import Eden
from src.networks.adam_continuous import ContinuousADAM


ALPHA = 0.1

GAMMA = 0.95

def normalize(x):

    x = np.asarray(x, dtype=float)

    norm = np.linalg.norm(x)

    return x / max(norm, 1e-12)

def epsilon_policy(q, epsilon):

    q = np.asarray(q, dtype=float)

    best = np.flatnonzero(q == q.max())

    p = np.full(
        len(q),
        epsilon / len(q)
    )

    p[best] += (
        (1.0 - epsilon) / len(best)
    )

    return p

def td_update(
    W, x, action, reward,
    next_x, done, epsilon, rule
):

    current_q = float(W[action] @ x)

    future = 0.0

    if not done:

        next_q = W @ next_x

        if rule == "q":

            future = float(next_q.max())

        elif rule == "expected":

            probabilities = epsilon_policy(
                next_q, epsilon
            )

            future = float(
                probabilities @ next_q
            )

        else:

            raise ValueError(rule)

    delta = (
        reward + GAMMA * future - current_q
    )

    scale = max(
        1.0,
        float(x @ x)
    )

    W[action] += (
        ALPHA * delta * x / scale
    )

    if not np.all(np.isfinite(W)):

        raise FloatingPointError(
            "Non-finite action weights"
        )

    if np.abs(W).max() > 10000:

        raise FloatingPointError(
            "Possible learning divergence"
        )

    return delta

class PredictiveADAM:

    def __init__(self, seed, mode, rule):

        self.seed = seed
        self.mode = mode
        self.rule = rule

        self.brain = None

        if mode in (
            "recurrent",
            "hybrid",
            "hybrid_exact"
        ):

            self.brain = ContinuousADAM(
                brain_seed=seed,
                individual_seed=seed,
                mode="recurrent",
                learning=False,
                reset_brain=False
            )

        if mode == "table":

            n_features = 512

        elif mode == "direct":

            n_features = 9

        elif mode == "recurrent":

            n_features = 25

        elif mode == "hybrid":

            n_features = 9 + 24

        elif mode == "hybrid_exact":

            n_features = 512 + 24

        else:

            raise ValueError(mode)

        self.W = np.zeros(
            (4, n_features),
            dtype=float
        )

    def reset_episode(self):

        # Reset once per independent episode.
        # Never reset between movements.

        if self.brain is not None:

            self.brain.network.reset()

    def features(self, observation,
                 ablate=False):

        observation = np.asarray(
            observation, dtype=float
        )

        assert observation.shape == (9,)

        assert np.all(
            (observation == 0)
            | (observation == 1)
        )

        # Preserve exact original observation.
        state = int(
            observation @ (2 ** np.arange(9))
        )

        if self.mode in (
            "table", "hybrid_exact"
        ):

            exact = np.zeros(512)
            exact[state] = 1.0

            if self.mode == "table":
                return exact

        direct = normalize(observation)

        if self.mode == "direct":

            return direct

        # EDEN-0001 has no physiological
        # inputs, so disable those channels.

        sensory = np.concatenate([
            observation,
            np.zeros(3)
        ])

        before = self.brain.neural_steps

        core = self.brain.neural_features(
            sensory
        )

        expected_steps = (
            self.brain.n_core
            * int(
                self.brain.decision_ms
                / self.brain.dt
            )
        )

        assert (
            self.brain.neural_steps - before
            == expected_steps
        )

        assert core.shape == (24,)

        assert np.all(np.isfinite(core))

        if ablate:

            core = np.zeros_like(core)

        if self.mode == "recurrent":

            # Constant feature permits a basic
            # action preference during silence.

            return np.concatenate([
                [0.25],
                core
            ])

        if self.mode == "hybrid":

            return np.concatenate([
                direct,
                0.5 * core
            ])

        return np.concatenate([
            exact,
            0.5 * core
        ])

    def act(self, x, epsilon, rng):

        p = epsilon_policy(
            self.W @ x,
            epsilon
        )

        return int(
            rng.choice(4, p=p)
        )

    def learn(
        self, x, action, reward,
        next_x, done, epsilon
    ):

        return td_update(
            self.W,
            x,
            action,
            reward,
            next_x,
            done,
            epsilon,
            self.rule
        )

def greedy_action(observation, rng):

    observation = np.asarray(observation)

    preferred = np.flatnonzero(
        (observation[:4] == 1)
        & (observation[4:8] == 0)
    )

    if len(preferred):

        return int(rng.choice(preferred))

    available = np.flatnonzero(
        observation[4:8] == 0
    )

    if len(available):

        return int(rng.choice(available))

    return int(rng.integers(4))
