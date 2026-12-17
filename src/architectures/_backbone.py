"""Extracted from experiments/EDEN-0006/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
from src.environment.eden_life import EdenLife
from . import _synapse as synapse

p3 = synapse.p3

p2 = synapse.p2

p1 = synapse.p1

ch = synapse.ch

N = 64

ACTIONS = 4

SENSORS = 9

MAX_ENERGY = 100.0

GAMMA = 0.95

VALUE_ALPHA = 0.15

PREDICTION_BETA = 0.30

RLS_FORGETTING = 0.995

def make_environment(seed, max_age):

    return EdenLife(
        seed=seed,
        max_age=max_age
    )

def observation(env):

    x = np.asarray(
        env.observe(),
        dtype=float
    ).reshape(-1)

    if x.shape != (SENSORS,):

        raise RuntimeError(
            f"Expected {SENSORS} EDEN sensors, "
            f"received shape {x.shape}"
        )

    if not np.all(
        (x == 0) | (x == 1)
    ):

        raise RuntimeError(
            "EDEN observations must be binary."
        )

    return x

def terminal(env, max_age):

    return (
        env.energy <= 0
        or env.age >= max_age
    )

def body_features(obs, energy, previous_action):

    action = np.zeros(ACTIONS)

    if previous_action is not None:
        action[previous_action] = 1.0

    return np.concatenate((
        2.0 * obs - 1.0,

        np.array([
            2.0 * np.clip(
                energy / MAX_ENERGY,
                0.0, 1.0
            ) - 1.0
        ]),

        action
    ))

class SensoryCode:

    def __init__(self, seed):

        rng = np.random.default_rng(
            seed + 10000
        )

        # Each environmental sensor is
        # represented by several neural inputs.
        #
        # No food direction or future state
        # is supplied by this mapping.

        self.indices = np.resize(
            np.arange(SENSORS),
            N
        )

        rng.shuffle(self.indices)

        self.signs = rng.choice(
            [-1.0, 1.0],
            size=N
        )

    def encode(self, obs):

        return (
            2.0 * obs[self.indices] - 1.0
        ) * self.signs

class NeuralBackbone:

    def __init__(self, W, seed):

        self.chronos = ch.ControlledNetwork(
            W, "ROT-M128", seed
        )

        self.equinox = ch.NativeNetwork(
            W, "EQUINOX-S63", seed
        )

        self.rate = ch.NativeNetwork(
            W, "RATE-S63", seed
        )

    def observe(self, pattern):

        C = self.chronos.observe(
            pattern
        )["state"]

        E = self.equinox.observe(
            pattern
        )["raw"]

        R = self.rate.observe(
            pattern
        )["raw"]

        assert C.shape == (128,)
        assert E.shape == (128,)
        assert R.shape == (64,)

        return C, E, R

class NeuralFeatureMap:

    def __init__(self, C, E, seed):

        self.pca_c = synapse.PCA(C, 8)
        self.pca_e = synapse.PCA(E, 8)

        X = self.expand(C, E)

        self.mean = X.mean(axis=0)

        std = X.std(axis=0)

        self.std = np.where(
            std > 1e-6, std, 1.0
        )

        rng = np.random.default_rng(
            seed + 20000
        )

        # 152 expanded features -> 48.
        #
        # Fixed projection, shared across
        # all TRINITY controllers.

        A = rng.normal(
            size=(X.shape[1], 48)
        )

        self.projection, _ = np.linalg.qr(
            A, mode="reduced"
        )

        # Compact representation of
        # RATE's sensory or retrieved code.

        A = rng.normal(size=(64, 16))

        self.rate_projection, _ = (
            np.linalg.qr(
                A, mode="reduced"
            )
        )

    def expand(self, C, E):

        Z = np.column_stack((
            self.pca_c.transform(C),
            self.pca_e.transform(E)
        ))

        return synapse.quadratic_features(Z)

    def transform(self, C, E, R):

        X = self.expand(
            C[None, :],
            E[None, :]
        )[0]

        X = np.clip(
            (X - self.mean) / self.std,
            -6.0, 6.0
        )

        ce = np.tanh(
            X @ self.projection
        )

        rate = np.tanh(
            R @ self.rate_projection
        )

        return np.concatenate((
            ce / np.sqrt(len(ce)),
            rate / np.sqrt(len(rate))
        ))

def calibrate(W, seed, code, budget):

    rng = np.random.default_rng(
        seed + 30000
    )

    env = make_environment(
        seed + 31000, 240
    )

    brain = NeuralBackbone(W, seed)

    C = np.empty((128, 128))
    E = np.empty((128, 128))

    for i in range(128):

        if i % 16 == 0:
            budget.check()

        if terminal(env, 240):

            env = make_environment(
                seed + 31001 + i,
                240
            )

            brain = NeuralBackbone(
                W, seed
            )

        pattern = code.encode(
            observation(env)
        )

        C[i], E[i], _ = brain.observe(
            pattern
        )

        env.step(
            int(rng.integers(ACTIONS))
        )

    assert np.all(np.isfinite(C))
    assert np.all(np.isfinite(E))

    return NeuralFeatureMap(
        C, E, seed
    )

class WorldModel:

    def __init__(self, dimension):

        # Predict nine next sensor values
        # and one normalized energy reward.

        self.W = np.zeros((
            ACTIONS,
            dimension,
            SENSORS + 1
        ))

        self.P = np.repeat(
            (10.0 * np.eye(dimension))[None],
            ACTIONS,
            axis=0
        )

    def predict_all(self, x):

        return np.einsum(
            "d,ado->ao",
            x,
            self.W
        )

    def update(self, x, action, target):

        W = self.W[action]
        P = self.P[action]

        prediction = x @ W

        error = target - prediction

        Px = P @ x

        denominator = (
            RLS_FORGETTING
            + float(x @ Px)
        )

        if denominator <= 0:
            raise FloatingPointError(
                "Invalid RLS denominator"
            )

        gain = Px / denominator

        self.W[action] += np.outer(
            gain,
            error
        )

        P = (
            P - np.outer(gain, Px)
        ) / RLS_FORGETTING

        self.P[action] = (
            P + P.T
        ) / 2.0

        assert np.all(
            np.isfinite(self.W[action])
        )

def epsilon_greedy(scores, epsilon):

    scores = np.asarray(scores)

    best = np.flatnonzero(
        np.isclose(
            scores, scores.max(),
            atol=1e-10,
            rtol=0.0
        )
    )

    probabilities = np.full(
        ACTIONS,
        epsilon / ACTIONS
    )

    probabilities[best] += (
        (1.0 - epsilon) / len(best)
    )

    return probabilities

class Adam:

    def __init__(
        self, W, seed, model,
        code, encoder, feature_map
    ):

        self.W = W
        self.seed = seed
        self.model = model

        self.code = code
        self.encoder = encoder
        self.feature_map = feature_map

        self.neural = model.startswith(
            "TRINITY"
        )

        self.predictive = model in (
            "TRINITY_PREDICT",
            "TRINITY_FULL"
        )

        self.associative = (
            model == "TRINITY_FULL"
        )

        self.memory = (
            p1.AssociativeMemory()
            if self.associative
            else None
        )

        # Common body features:
        # 9 sensory + 1 energy + 4 previous action.

        self.dimension = (
            14 + 64 + 1
            if self.neural
            else 14 + 1
        )

        self.Q = np.zeros((
            ACTIONS,
            self.dimension
        ))

        self.world = (
            WorldModel(self.dimension)
            if self.predictive
            else None
        )

        self.memory_hits = 0
        self.memory_changes = 0

        self.reset_body()

    def reset_body(self):

        self.previous_action = None

        if self.neural:

            self.brain = NeuralBackbone(
                self.W,
                self.seed
            )

        # Neural activity is reset when
        # entering another evaluation world.
        #
        # Learned weights and associative
        # memories remain available.

        if self.memory is not None:
            self.memory.previous = None

    def features(
        self, obs, energy,
        training
    ):

        body = body_features(
            obs, energy,
            self.previous_action
        )

        body = body / np.sqrt(
            len(body)
        )

        if not self.neural:

            return np.concatenate((
                body,
                [1.0]
            ))

        pattern = self.code.encode(obs)

        C, E, R = self.brain.observe(
            pattern
        )

        encoded = self.encoder.encode(R)

        retrieved = encoded

        if self.associative:

            if self.memory.writes > 0:

                candidate, accepted, _, _ = (
                    p2.gated_reconstruction(
                        self.memory,
                        encoded
                    )
                )

                if accepted:

                    retrieved = candidate

                    self.memory_hits += 1

                    self.memory_changes += int(
                        np.any(
                            candidate != encoded
                        )
                    )

            # Retrieval uses only earlier
            # memories. Consolidation occurs
            # after the current retrieval.

            if training:

                self.memory.observe(
                    encoded
                )

        neural = self.feature_map.transform(
            C, E, retrieved
        )

        x = np.concatenate((
            body,
            neural,
            [1.0]
        ))

        assert len(x) == self.dimension
        assert np.all(np.isfinite(x))

        return x

    def values(self, x):

        return self.Q @ x

    def action_scores(self, x):

        scores = self.values(x)

        if self.predictive:

            predicted_reward = (
                self.world.predict_all(x)[:, -1]
            )

            scores = scores + (
                PREDICTION_BETA
                * np.clip(
                    predicted_reward,
                    -1.0, 1.0
                )
            )

        return scores

    def probabilities(self, x, epsilon):

        if self.model == "RANDOM":

            return np.full(
                ACTIONS, 1.0 / ACTIONS
            )

        return epsilon_greedy(
            self.action_scores(x),
            epsilon
        )

    def choose(self, x, epsilon, rng):

        p = self.probabilities(
            x, epsilon
        )

        return int(
            rng.choice(ACTIONS, p=p)
        )

    def learn(
        self, x, action, reward,
        next_x, next_obs,
        done, epsilon
    ):

        if self.model == "RANDOM":
            return

        if done:

            target = reward

        else:

            p = self.probabilities(
                next_x, epsilon
            )

            expected_value = float(
                p @ self.values(next_x)
            )

            target = (
                reward
                + GAMMA * expected_value
            )

        delta = (
            target
            - float(self.Q[action] @ x)
        )

        self.Q[action] += (

            VALUE_ALPHA
            * delta
            * x
            / max(1.0, float(x @ x))
        )

        if self.predictive:

            target_world = np.concatenate((
                next_obs,
                [reward]
            ))

            self.world.update(
                x, action,
                target_world
            )
