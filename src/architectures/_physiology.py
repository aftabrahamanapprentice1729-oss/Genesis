"""Extracted from experiments/EDEN-0005B/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
import sys
import csv
import time
import numpy as np
from src.environment.eden_life import EdenLife
from . import _lifetime as eden5

nav = eden5.nav

ADULT_STEPS = 300

INITIAL_ENERGY = 60.0

SUPPORT_FLOOR = 60.0

FOOD_ENERGY = 18.0

METABOLISM = 1.0

COLLISION_COST = 0.2

GAMMA = nav.GAMMA

SURVIVAL_REWARD = 0.05

DEATH_PENALTY = 1.0

class DevelopmentalWorld(EdenLife):

    FOOD_ENERGY = FOOD_ENERGY

    def __init__(self, seed, juvenile_steps):

        super().__init__(
            seed=seed,
            max_age=juvenile_steps + ADULT_STEPS
        )

        self.energy = INITIAL_ENERGY

        self.juvenile_steps = juvenile_steps
        self.total_support = 0.0

    def transition(self, action):

        age_before = self.age

        old_energy = self.energy
        old_food = self.food_eaten
        old_collisions = self.collisions

        observation, _, done = self.step(action)

        ate = self.food_eaten > old_food

        collision = (
            self.collisions > old_collisions
        )

        # Record natural physiological consequences
        # before providing developmental support.

        natural_energy = self.energy

        support = 0.0

        if age_before < self.juvenile_steps:

            assert self.alive, (
                "Unexpected juvenile starvation"
            )

            support = max(
                0.0,
                SUPPORT_FLOOR - self.energy
            )

            self.energy += support
            self.total_support += support

        assert 0.0 <= self.energy <= 100.0

        return {
            "observation": observation,
            "done": done,
            "alive": self.alive,
            "ate": ate,
            "collision": collision,
            "old_energy": old_energy,
            "natural_energy": natural_energy,
            "new_energy": self.energy,
            "support": support
        }

def calculate_reward(mode, transition):

    old = transition["old_energy"]

    natural = transition["natural_energy"]

    new = transition["new_energy"]

    alive = transition["alive"]

    ate = float(transition["ate"])

    collision = float(
        transition["collision"]
    )

    # Support is excluded from metabolic flux.

    flux = (
        FOOD_ENERGY * ate
        - METABOLISM
        - COLLISION_COST * collision
    ) / FOOD_ENERGY

    if mode == "clipped":

        return (
            natural - old
        ) / FOOD_ENERGY

    if mode == "flux":

        return flux

    if mode == "flux_death":

        return (
            flux
            - DEATH_PENALTY * float(not alive)
        )

    if mode == "survival":

        return (
            SURVIVAL_REWARD * float(alive)
        )

    if mode == "shaped_survival":

        old_phi = old / 100.0

        # Use the actual successor state,
        # including developmental support.
        # Terminal potential is always zero.

        next_phi = (
            new / 100.0
            if alive
            else 0.0
        )

        return (
            SURVIVAL_REWARD * float(alive)
            + GAMMA * next_phi
            - old_phi
        )

    if mode == "frozen":

        return 0.0

    raise ValueError(mode)
