"""Extracted from experiments/EDEN-0005C/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from copy import deepcopy
import sys
import csv
import time
import numpy as np
from . import _physiology as old

nav = old.nav

eden5 = old.eden5

JUVENILE = 600

ADULT = 300

ALPHA = nav.ALPHA

GAMMA = nav.GAMMA

TEMPERATURE = 0.10

def policy(q, name):

    q = np.asarray(q, dtype=float)

    if name == "softmax":

        logits = (q - q.max()) / TEMPERATURE

        p = np.exp(logits)
        p /= p.sum()

    else:

        epsilon = {
            "eps0": 0.0,
            "eps20": 0.20,
            "eps50": 0.50
        }[name]

        p = nav.epsilon_policy(q, epsilon)

    assert np.all(np.isfinite(p))
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0)

    return p

def learn(
    W, x, action, reward,
    next_x, terminal, policy_name
):

    current = float(W[action] @ x)

    future = 0.0

    if not terminal:

        assert next_x is not None

        next_q = W @ next_x

        next_p = policy(
            next_q,
            policy_name
        )

        future = float(next_p @ next_q)

    delta = reward + GAMMA * future - current

    scale = max(1.0, float(x @ x))

    W[action] += ALPHA * delta * x / scale

    if not np.all(np.isfinite(W)):
        raise FloatingPointError(
            "Non-finite weights"
        )

    if np.abs(W).max() > 10000:
        raise FloatingPointError(
            "Possible learning divergence"
        )

    return delta

class Trial:

    def __init__(
        self,
        seed,
        world_seed,
        juvenile_steps,
        initial_weights=None,
        greedy=False
    ):

        self.world = old.DevelopmentalWorld(
            world_seed,
            juvenile_steps
        )

        self.rng = np.random.default_rng(
            seed * 1000000 + world_seed
        )

        self.greedy = greedy

        self.adam = None

        if not greedy:

            self.adam = eden5.LifetimeADAM(
                seed=seed,
                mode="hybrid",
                initial_weights=initial_weights
            )

        self.observation = self.world.observe()

        self.x = (
            None if greedy
            else self.adam.features(
                self.observation,
                self.world.energy
            )
        )

    @property
    def weights(self):

        return (
            None if self.adam is None
            else self.adam.W
        )

    def advance(
        self,
        steps,
        policy_name,
        learning
    ):

        world = self.world

        start_age = world.age
        start_energy = world.energy

        start_weights = (
            None if self.adam is None
            else self.weights.copy()
        )

        food_before = world.food_eaten
        collision_before = world.collisions

        visible = 0
        correct = 0

        no_food_steps = 0
        no_food_collisions = 0

        no_food_moves = 0
        no_food_revisits = 0

        visited = {world.position}

        entropy = []

        energy_history = [world.energy]

        for _ in range(steps):

            if world.done:
                break

            preferred = np.flatnonzero(

                (self.observation[:4] == 1)
                & (self.observation[4:8] == 0)

            )

            if self.greedy:

                action = nav.greedy_action(
                    self.observation,
                    self.rng
                )

            else:

                p = policy(
                    self.weights @ self.x,
                    policy_name
                )

                action = int(
                    self.rng.choice(4, p=p)
                )

                entropy.append(
                    -np.sum(
                        p * np.log(p + 1e-12)
                    )
                )

            if len(preferred):

                visible += 1
                correct += int(
                    action in preferred
                )

            else:

                no_food_steps += 1

            tr = world.transition(action)

            reward = old.calculate_reward(
                "clipped", tr
            )

            if not len(preferred):

                no_food_collisions += int(
                    tr["collision"]
                )

                if not tr["collision"]:

                    no_food_moves += 1

                    no_food_revisits += int(
                        world.position in visited
                    )

            visited.add(world.position)

            if self.adam is not None:

                self.adam.recent_food = float(
                    tr["ate"]
                )

                terminal = not tr["alive"]

                next_x = None

                # Integrate the next observation
                # exactly once.

                if tr["alive"] and (
                    not tr["done"] or learning
                ):

                    next_x = self.adam.features(
                        tr["observation"],
                        world.energy
                    )

                if learning:

                    learn(
                        self.weights,
                        self.x,
                        action,
                        reward,
                        next_x,
                        terminal,
                        policy_name
                    )

                self.x = next_x

            self.observation = tr["observation"]

            energy_history.append(world.energy)

        age = world.age - start_age

        weight_change = 0.0

        if start_weights is not None:

            weight_change = float(
                np.linalg.norm(
                    self.weights - start_weights
                )
            )

            if not learning:

                np.testing.assert_array_equal(
                    self.weights,
                    start_weights
                )

        return {

            "age": age,

            "survived": int(
                world.alive and age == steps
            ),

            "food": (
                world.food_eaten - food_before
            ),

            "collisions": (
                world.collisions - collision_before
            ),

            "start_energy": start_energy,

            "end_energy": world.energy,

            "visible": visible,

            "correct": correct,

            "no_food_steps": no_food_steps,

            "no_food_collisions":
                no_food_collisions,

            "no_food_moves": no_food_moves,

            "no_food_revisits":
                no_food_revisits,

            "unique_cells": len(visited),

            "entropy": (
                float(np.mean(entropy))
                if entropy else np.nan
            ),

            "weight_change": weight_change,

            "energy_history": np.array(
                energy_history
            )
        }

ADAM = Trial


def create(seed=46, world_seed=47000, *, juvenile_steps=JUVENILE):
    return ADAM(seed, world_seed, juvenile_steps)
