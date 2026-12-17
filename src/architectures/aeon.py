"""Extracted from experiments/EDEN-0006B/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from copy import deepcopy
import argparse
import json
import sys
import time
import numpy as np
from . import adam as original
from . import _backbone as e6

p3 = e6.p3

p1 = e6.p1

p2 = e6.p2

JUVENILE = original.JUVENILE

ADULT = original.ADULT

ALPHA = original.ALPHA

GAMMA = original.GAMMA

LAMBDA = 0.50

RESIDUAL_DIM = 64

FORECAST_DIM = 10

def calibrate(seed, budget):

    W, _ = e6.ch.c2.build_reference(seed)

    W = np.asarray(W, dtype=float)

    code = e6.SensoryCode(seed)

    encoder = p1.RateEncoder(W, seed)

    # Use the ORIGINAL protected environment,
    # not the lower-energy EDEN-0006 environment.

    world = original.old.DevelopmentalWorld(
        seed + 81000, JUVENILE
    )

    brain = e6.NeuralBackbone(W, seed)

    rng = np.random.default_rng(seed + 82000)

    C = np.empty((128, 128))
    E = np.empty((128, 128))

    for i in range(128):

        if i % 16 == 0:
            budget.check()

        observation = world.observe()

        C[i], E[i], _ = brain.observe(
            code.encode(observation)
        )

        world.transition(int(rng.integers(4)))

    feature_map = e6.NeuralFeatureMap(
        C, E, seed
    )

    return W, code, encoder, feature_map

class ResidualADAM:

    def __init__(
        self,
        seed,
        world_seed,
        mode,
        calibration,
        juvenile_steps=JUVENILE,
        initial_weights=None,
        learning=True
    ):

        # Instantiate the actual original ADAM.
        # Its internal electrical state, sensory
        # features and body are preserved.

        self.trial = original.Trial(
            seed,
            world_seed,
            juvenile_steps,
            initial_weights=initial_weights
        )

        self.seed = seed
        self.mode = mode

        self.neural = (
            mode == "ADAM_TRINITY"
        )

        self.influence = LAMBDA

        self.use_memory = self.neural
        self.use_prediction = True

        self.previous_action = None
        self.history = np.zeros((3, 9))

        self.memory_hits = 0
        self.memory_changes = 0

        # Exactly the same additional trainable
        # parameter count in both residual models.

        self.V = np.zeros((
            4,
            RESIDUAL_DIM + FORECAST_DIM
        ))

        base_dim = len(self.trial.x)

        self.world_model = e6.WorldModel(
            base_dim + RESIDUAL_DIM + 1
        )

        W, code, encoder, feature_map = (
            calibration
        )

        self.code = code
        self.encoder = encoder
        self.feature_map = feature_map

        if self.neural:

            self.brain = e6.NeuralBackbone(
                W, seed
            )

            self.memory = (
                p1.AssociativeMemory()
            )

        else:

            self.memory = None

            rng = np.random.default_rng(
                seed + 83000
            )

            # Same 64-dimensional residual input.
            # This control sees current and recent
            # observations and uses nonlinear
            # random features without neural dynamics.

            self.direct_projection = rng.normal(
                0.0,
                1.0 / np.sqrt(34),
                size=(34, RESIDUAL_DIM)
            )

        self.observe(learning)

    @property
    def world(self):

        return self.trial.world

    @property
    def W(self):

        return self.trial.weights

    def retrieve(self, encoded, count=True):

        if (
            not self.use_memory
            or self.memory is None
            or self.memory.writes == 0
        ):

            return encoded

        candidate, accepted, _, _ = (
            p2.gated_reconstruction(
                self.memory,
                encoded
            )
        )

        if accepted:

            if count:

                self.memory_hits += 1

                self.memory_changes += int(
                    np.any(candidate != encoded)
                )

            return candidate

        return encoded

    def observe(self, learning):

        obs = np.asarray(
            self.trial.observation,
            dtype=float
        )

        assert obs.shape == (9,)

        if self.neural:

            C, E, R = self.brain.observe(
                self.code.encode(obs)
            )

            encoded = self.encoder.encode(R)

            self.C = C.copy()
            self.E = E.copy()
            self.encoded = encoded.copy()

            retrieved = self.retrieve(
                encoded
            )

            self.z = self.feature_map.transform(
                C, E, retrieved
            )

            # Consolidation after retrieval:
            # no future experience is used.

            if learning and self.use_memory:

                self.memory.observe(encoded)

        else:

            self.history[:-1] = (
                self.history[1:].copy()
            )

            self.history[-1] = 2.0 * obs - 1.0

            fraction = self.world.energy / 100.0

            body = np.array([
                fraction,
                float(fraction < 0.30),
                self.trial.adam.recent_food
            ])

            previous = np.zeros(4)

            if self.previous_action is not None:

                previous[self.previous_action] = 1.0

            direct = np.concatenate((
                self.history.ravel(),
                body,
                previous
            ))

            assert len(direct) == 34

            self.z = np.tanh(
                direct @ self.direct_projection
            )

        # Match the total feature scale across
        # both residual configurations.

        self.z = self.z / max(
            1.0, np.linalg.norm(self.z)
        )

        assert self.z.shape == (RESIDUAL_DIM,)
        assert np.all(np.isfinite(self.z))

    def disable_memory(self):

        # Counterfactual ablation without
        # advancing the neural simulation.

        self.use_memory = False

        if self.neural:

            self.z = self.feature_map.transform(
                self.C,
                self.E,
                self.encoded
            )

            self.z /= max(
                1.0, np.linalg.norm(self.z)
            )

    def model_input(self):

        return np.concatenate((
            self.trial.x,
            self.z,
            [1.0]
        ))

    def action_features(self):

        x = self.model_input()

        if self.use_prediction:

            predictions = (
                self.world_model.predict_all(x)
            )

            # Predicted next observation.
            sensory = np.clip(
                predictions[:, :9],
                0.0, 1.0
            )

            # Predicted natural energy reward.
            reward = np.clip(
                predictions[:, 9:],
                -1.0, 1.0
            )

            forecast = np.column_stack((
                sensory, reward
            )) / np.sqrt(FORECAST_DIM)

        else:

            forecast = np.zeros((
                4, FORECAST_DIM
            ))

        return np.column_stack((
            np.broadcast_to(
                self.z, (4, RESIDUAL_DIM)
            ),
            forecast
        ))

    def values(self, features):

        base = self.W @ self.trial.x

        correction = np.einsum(
            "ad,ad->a",
            self.V,
            features
        )

        return (
            base
            + self.influence * correction
        )

    def plastic_state(self):

        state = [
            self.W.copy(),
            self.V.copy(),
            self.world_model.W.copy(),
            self.world_model.P.copy()
        ]

        if self.memory is not None:

            state.append(
                self.memory.W.copy()
            )

            state.append(
                np.array([self.memory.writes])
            )

        return state

    def advance(
        self,
        steps,
        learning,
        budget,
        stress=False
    ):

        start_age = self.world.age
        start_energy = self.world.energy

        food_before = self.world.food_eaten
        collisions_before = self.world.collisions

        support_before = self.world.total_support

        hits_before = self.memory_hits
        changes_before = self.memory_changes

        writes_before = (
            self.memory.writes
            if self.memory is not None
            else 0
        )

        old_state = (
            None if learning
            else self.plastic_state()
        )

        energies = [self.world.energy]

        model_error = 0.0
        reward_error = 0.0

        correction_magnitude = 0.0

        updates = 0

        for i in range(steps):

            if self.world.done:
                break

            if i % 16 == 0:
                budget.check()

            # Same external challenge for all
            # models, introduced after 150
            # adult steps without notification.

            if stress and i >= 150:
                self.world.FOOD_ENERGY = 15.0

            base_x = self.trial.x

            model_x = self.model_input()

            features = self.action_features()

            q = self.values(features)

            correction_magnitude += float(
                np.mean(np.abs(
                    q - self.W @ base_x
                ))
            )

            # EXACT original softmax policy.

            probabilities = original.policy(
                q, "softmax"
            )

            action = int(
                self.trial.rng.choice(
                    4, p=probabilities
                )
            )

            forecast = (
                self.world_model
                .predict_all(model_x)[action]
            )

            transition = self.world.transition(
                action
            )

            # EXACT original reward function.
            # Juvenile support is excluded.

            reward = original.old.calculate_reward(
                "clipped",
                transition
            )

            target_world = np.concatenate((
                transition["observation"],
                [reward]
            ))

            model_error += float(np.mean(
                (
                    np.clip(
                        forecast[:9],
                        0.0, 1.0
                    )
                    - target_world[:9]
                ) ** 2
            ))

            reward_error += float(
                (forecast[-1] - reward) ** 2
            )

            self.previous_action = action

            self.trial.observation = (
                transition["observation"]
            )

            self.trial.adam.recent_food = float(
                transition["ate"]
            )

            terminal = not transition["alive"]

            # Preserve the original distinction:
            # death is terminal; reaching the
            # experimental age limit is truncation.

            next_x = None

            if transition["alive"] and (
                not transition["done"]
                or learning
            ):

                next_x = (
                    self.trial.adam.features(
                        self.trial.observation,
                        self.world.energy
                    )
                )

            self.trial.x = next_x

            future = 0.0

            if next_x is not None:

                self.observe(learning)

                if not terminal:

                    next_features = (
                        self.action_features()
                    )

                    next_q = self.values(
                        next_features
                    )

                    next_p = original.policy(
                        next_q, "softmax"
                    )

                    future = float(
                        next_p @ next_q
                    )

            if learning:

                if self.influence == 0.0:

                    # Exact reference update when
                    # the residual pathway is off.

                    original.learn(
                        self.W,
                        base_x,
                        action,
                        reward,
                        next_x,
                        terminal,
                        "softmax"
                    )

                else:

                    delta = (
                        reward
                        + GAMMA * future
                        - q[action]
                    )

                    # Original ADAM learning rate
                    # and feature normalization.

                    self.W[action] += (
                        ALPHA
                        * delta
                        * base_x
                        / max(
                            1.0,
                            float(base_x @ base_x)
                        )
                    )

                    # Supplementary gradient
                    # scaled by its contribution.

                    f = features[action]

                    self.V[action] += (
                        ALPHA
                        * self.influence
                        * delta
                        * f
                        / max(1.0, float(f @ f))
                    )

                if self.use_prediction:

                    self.world_model.update(
                        model_x,
                        action,
                        target_world
                    )

                updates += 1

                assert np.all(np.isfinite(self.W))
                assert np.all(np.isfinite(self.V))

                if (
                    np.abs(self.W).max() > 10000
                    or np.abs(self.V).max() > 10000
                ):

                    raise FloatingPointError(
                        "Possible learning divergence"
                    )

            energies.append(self.world.energy)

        age = self.world.age - start_age

        if not learning:

            for before, after in zip(
                old_state,
                self.plastic_state()
            ):

                np.testing.assert_array_equal(
                    before, after
                )

        writes = (
            self.memory.writes - writes_before
            if self.memory is not None
            else 0
        )

        return {
            "age": int(age),

            "survived": int(
                self.world.alive
                and age == steps
            ),

            "food": int(
                self.world.food_eaten - food_before
            ),

            "collisions": int(
                self.world.collisions
                - collisions_before
            ),

            "start_energy": float(start_energy),
            "end_energy": float(self.world.energy),

            "mean_energy": float(
                np.mean(
                    energies[1:]
                    if age else energies
                )
            ),

            "support": float(
                self.world.total_support
                - support_before
            ),

            "updates": updates,

            "sensor_mse":
                model_error / max(age, 1),

            "reward_mse":
                reward_error / max(age, 1),

            "memory_hits":
                self.memory_hits - hits_before,

            "memory_changes":
                self.memory_changes - changes_before,

            "memory_writes": writes,

            "correction_magnitude":
                correction_magnitude / max(age, 1)
        }

# Public name. The original class and mode string remain unchanged.
AEON = ResidualADAM


def create(seed=46, world_seed=47000, *, budget=None, juvenile_steps=JUVENILE):
    """Create a newborn AEON with the exact HOMEOSTASIS calibration."""
    if budget is None:
        budget = p3.RuntimeBudget(180)
    return AEON(seed, world_seed, "ADAM_TRINITY", calibrate(seed, budget),
                juvenile_steps=juvenile_steps)
