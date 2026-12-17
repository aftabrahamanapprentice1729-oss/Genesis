
"""GENESIS AEON-S v0.2 — SYMBIOSIS."""
import numpy as np
from . import aeon, trinity


def context(brain, encoder, memory, pattern, k, use_memory):
    raw = np.stack([
        brain.rate.observe(pattern)['raw']
        for _ in range(k)
    ])

    encoded = trinity.p3.bipolar(
        encoder.features(raw) @ encoder.W
    )

    cue = trinity.p3.majority(encoded[None])[0]

    if not use_memory or memory.writes == 0:
        return cue, cue.copy(), False

    g = trinity.gate(
        memory, cue[None],
        trinity.p3.CONTEXT_DISTANCE
    )

    return (
        cue,
        g['forwarded'][0].copy(),
        bool(g['accepted'][0])
    )


class FusionMap:
    def __init__(self, C, E, seed):
        self.pca_c = trinity.PCA(C, 12)
        self.pca_e = trinity.PCA(E, 12)

        self.fusion = trinity.Fusion(
            self.expand(C, E),
            '128',
            seed + 40000
        )

        rng = np.random.default_rng(seed + 40001)

        self.bridge = np.linalg.qr(
            rng.normal(size=(128, 64)),
            mode='reduced'
        )[0]

    def expand(self, C, E):
        p = np.c_[
            self.pca_c.transform(C),
            self.pca_e.transform(E)
        ]
        return trinity.quadratic_features(p)

    def native(self, C, E):
        return self.fusion.transform(
            self.expand(C[None], E[None])
        )[0, :-1]

    def transform(self, C, E, R):
        z = np.tanh(
            self.native(C, E) @ self.bridge
        )
        return z / max(1., np.linalg.norm(z))


def calibrate(seed, budget, k):
    e = aeon.e6
    W, _ = e.ch.c2.build_reference(seed)
    W = np.asarray(W, dtype=float)

    code = e.SensoryCode(seed)
    encoder = trinity.RateEncoder(W, seed)
    brain = e.NeuralBackbone(W, seed)
    memory = trinity.AssociativeMemory()

    world = aeon.original.old.DevelopmentalWorld(
        seed + 81000, aeon.JUVENILE
    )

    rng = np.random.default_rng(seed + 82000)

    C, E = [], []

    for _ in range(128):
        budget.check()

        cue, f, _ = context(
            brain, encoder, memory,
            code.encode(world.observe()),
            k, True
        )

        C.append(
            brain.chronos.observe(f)['state'].copy()
        )

        E.append(
            brain.equinox.observe(f)['raw'].copy()
        )

        memory.observe(cue)
        world.transition(int(rng.integers(4)))

    return (
        W, code, encoder,
        FusionMap(np.stack(C), np.stack(E), seed)
    )


class AEONS2(aeon.AEON):
    def __init__(self, seed, world_seed, calibration, k=5):
        self.k = k

        super().__init__(
            seed, world_seed,
            'ADAM_TRINITY', calibration
        )

    def observe(self, learning):
        cue, f, accepted = context(
            self.brain,
            self.encoder,
            self.memory,
            self.code.encode(self.trial.observation),
            self.k,
            self.use_memory
        )

        self.encoded = cue.copy()
        self.forwarded = f.copy()

        self.memory_hits += int(accepted)
        self.memory_changes += int(
            accepted and np.any(f != cue)
        )

        self.C = self.brain.chronos.observe(f)['state'].copy()
        self.E = self.brain.equinox.observe(f)['raw'].copy()

        self.native_cognitive = self.feature_map.native(
            self.C, self.E
        )

        self.z = self.feature_map.transform(
            self.C, self.E, f
        )

        if learning and self.use_memory:
            self.memory.observe(cue)

        assert self.z.shape == (64,)
        assert np.isfinite(self.z).all()

    def disable_memory(self):
        self.use_memory = False


def create(
    seed=46,
    world_seed=47000,
    *,
    budget=None,
    k=5,
    calibration=None
):
    if k not in (1, 5):
        raise ValueError('k must be 1 or 5')

    if budget is None:
        budget = trinity.RuntimeBudget(180)

    if calibration is None:
        calibration = calibrate(seed, budget, k)

    return AEONS2(
        seed, world_seed, calibration, k
    )
