"""Standalone CONTEXT/SYNAPSE implementation with a persistent streaming interface.

The original batch algorithms are exported unchanged. The new facade is
checked against them; it is not an experimentally optimized architecture.
"""
import numpy as np
from . import chronos as ch, _parallel as p1, _perception as p2, _context as p3, _synapse as synapse
from ._parallel import Trinity as ParallelTrinity, RateEncoder, AssociativeMemory, Fusion, Predictor
from ._perception import TrinityV2, OnlinePredictor
from ._context import RuntimeBudget, perception, neural_features, gate, repeated_observations
from ._synapse import PCA, quadratic_features, collect, make_feature_sets


class Trinity:
    """CONTEXT -> CHRONOS/EQUINOX -> 12+12 PCA -> quadratic -> 128+1 -> 4 scores.

    Stores calibrated encoder, associative matrix, PCA, fusion and learner.
    The historical SYNAPSE train/test reset is explicit via start_stream().
    Each observe() takes five repeated bipolar 64-component observations.
    learn() receives the subsequently observed symbol ID, not a future input.
    """
    def __init__(self, W, seed, encoder, memory, pca_c, pca_e, fusion, learner):
        self.W = W.copy()
        self.seed = seed
        self.encoder = encoder
        self.memory = memory
        self.pca_c = pca_c
        self.pca_e = pca_e
        self.fusion = fusion
        self.learner = learner
        self.start_stream()

    @classmethod
    def from_reference(cls, seed=172, train_count=1200, budget=None):
        """Reproduce SYNAPSE's CE_quadratic128 training (synthetic benchmark)."""
        if budget is None:
            budget = RuntimeBudget(180)
        if train_count < 64:
            raise ValueError("train_count must be >= 64")
        W, _ = ch.c2.build_reference(seed)
        W = np.asarray(W, dtype=float)
        patterns = p1.make_patterns(seed + 10000)
        encoder, memory, _ = p1.prepare_memory(W, seed, patterns)
        ids, _ = p3.make_world(seed + 71000, train_count, changing=False)
        data = collect(W, seed, patterns, encoder, memory, ids, 0.0,
                       np.random.default_rng(seed + 73000), budget, {}, clean_reference=True)
        split = train_count // 2
        pc = PCA(data['C'][:split], 12)
        pe = PCA(data['E'][:split], 12)
        X = quadratic_features(np.column_stack((pc.transform(data['C']), pe.transform(data['E']))))[split:]
        fusion = Fusion(X, '128', seed + 40000)
        learner = OnlinePredictor(fusion.transform(X), ids[3:][split:], 'frozen')
        obj = cls(W, seed, encoder, memory, pc, pe, fusion, learner)
        obj.patterns = patterns.copy()
        return obj

    def start_stream(self):
        self.rate = ch.NativeNetwork(self.W, 'RATE-S63', self.seed)
        self.chronos = ch.ControlledNetwork(self.W, 'ROT-M128', self.seed)
        self.equinox = ch.NativeNetwork(self.W, 'EQUINOX-S63', self.seed)
        self.events = 0
        self.last_features = None
        self.last_scores = None

    def observe(self, observations, *, clean_reference=None):
        """Return current representation and next-symbol prediction.

        clean_reference is the original benchmark's privileged clean control;
        do not supply it in autonomous inference.
        """
        obs = np.asarray(observations)
        if obs.shape != (p3.K, 64) or not np.all((obs == 1) | (obs == -1)):
            raise ValueError('Expected five bipolar 64-component observations')
        raw = np.stack([self.rate.observe(p)['raw'] for p in obs])
        encoded = p3.bipolar(self.encoder.features(raw) @ self.encoder.W)
        accumulated = p3.majority(encoded[None, :, :])
        context = p3.gate(self.memory, accumulated, p3.CONTEXT_DISTANCE)
        forwarded = context['forwarded'][0]
        if clean_reference is not None:
            forwarded = np.asarray(clean_reference)
            if forwarded.shape != (64,) or not np.all((forwarded == 1) | (forwarded == -1)):
                raise ValueError('Invalid privileged clean control')
        C = self.chronos.observe(forwarded)['state']
        E = self.equinox.observe(forwarded)['raw']
        compressed = np.column_stack((self.pca_c.transform(C[None]), self.pca_e.transform(E[None])))
        x = self.fusion.transform(quadratic_features(compressed))[0]
        prediction, scores = self.learner.predict(x)
        self.last_features = x.copy()
        self.last_scores = scores.copy()
        self.events += 1
        return {'C': C, 'E': E, 'mean_rate': raw.mean(axis=0), 'forwarded': forwarded.copy(),
                'accepted': bool(context['accepted'][0]), 'features': x, 'prediction': prediction,
                'scores': scores, 'warmup': self.events <= 2}

    def learn(self, target):
        """Call once after the predicted next symbol is actually observed."""
        if self.last_features is None or self.events <= 2:
            raise ValueError('No eligible pending prediction')
        if not isinstance(target, (int, np.integer)) or not 0 <= target < 4:
            raise ValueError('Expected symbol ID 0..3')
        reset = self.learner.learn(self.last_features, target, self.last_scores)
        self.last_features = None
        self.last_scores = None
        return reset
