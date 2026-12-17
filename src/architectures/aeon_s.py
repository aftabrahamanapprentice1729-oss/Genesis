
"""
PROJECT GENESIS
AEON-S v0.1

Isolated serial sensory-routing candidate.
Original ADAM and AEON learning mechanisms preserved.
"""

import numpy as np
from . import aeon


def calibrate(seed, budget):

    e = aeon.e6

    W, _ = e.ch.c2.build_reference(seed)

    W = np.asarray(W, dtype=float)

    code = e.SensoryCode(seed)

    encoder = aeon.p1.RateEncoder(W, seed)

    brain = e.NeuralBackbone(W, seed)

    world = aeon.original.old.DevelopmentalWorld(
        seed + 81000,
        aeon.JUVENILE
    )

    rng = np.random.default_rng(seed + 82000)

    C = np.empty((128, 128))
    E = np.empty((128, 128))

    for i in range(128):

        budget.check()

        pattern = code.encode(world.observe())

        R = brain.rate.observe(pattern)['raw']

        forwarded = encoder.encode(R)

        C[i] = brain.chronos.observe(
            forwarded
        )['state']

        E[i] = brain.equinox.observe(
            forwarded
        )['raw']

        world.transition(
            int(rng.integers(4))
        )

    feature_map = e.NeuralFeatureMap(
        C, E, seed
    )

    return W, code, encoder, feature_map


class AEONS(aeon.AEON):

    def observe(self, learning):

        obs = np.asarray(
            self.trial.observation,
            dtype=float
        )

        assert obs.shape == (9,)
        assert self.neural

        # 1. RATE-S processes sensory input.

        R = self.brain.rate.observe(
            self.code.encode(obs)
        )['raw']

        # 2. Perceptual encoding.

        self.encoded = self.encoder.encode(
            R
        ).copy()

        # 3. Associative reconstruction.

        forwarded = self.retrieve(
            self.encoded
        ).copy()

        self.forwarded = forwarded

        # 4. SERIAL sensory routing.

        self.C = self.brain.chronos.observe(
            forwarded
        )['state'].copy()

        self.E = self.brain.equinox.observe(
            forwarded
        )['raw'].copy()

        # 5. Original AEON feature integration.

        self.z = self.feature_map.transform(
            self.C,
            self.E,
            forwarded
        )

        self.z /= max(
            1.,
            np.linalg.norm(self.z)
        )

        # 6. Consolidation occurs after retrieval.

        if learning and self.use_memory:

            self.memory.observe(
                self.encoded
            )

        assert self.z.shape == (64,)
        assert np.isfinite(self.z).all()

    def disable_memory(self):

        # Cannot retroactively undo a stimulus
        # that already entered the oscillators.
        # Future observations bypass retrieval.

        self.use_memory = False


def create(
    seed=46,
    world_seed=47000,
    *,
    budget=None,
    calibration=None
):

    if budget is None:

        budget = aeon.p3.RuntimeBudget(180)

    if calibration is None:

        calibration = calibrate(seed, budget)

    return AEONS(
        seed,
        world_seed,
        'ADAM_TRINITY',
        calibration
    )
