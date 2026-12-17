"""The common event codec and scoped native-state interventions."""

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.architectures import trinity
from src.checkpointing import load
from src.cognition.composition import SymbolReadout
from src.cognition.logos import Logos, PATHS, Stream, state_digest
from noesis_world import CUE, ERASED, OBJECT, OBJECTS, DELAYS, event, payload, prompt

ARCHITECTURES = {"TRINITY-S": "TRINITY", "AEON": "AEON", "AEON-S2-K1": "AEON-S2-K1"}
CONTROLS = ("history", "current", "reservoir", "relational")
NATIVE_VARIANTS = ("reset", "shuffled", "chronos", "equinox", "compressed")
DIAGNOSTIC_VARIANTS = ("cached_cue", "matched_fillers")
ROOT = Path(__file__).resolve().parents[2]


def load_engine(name, config):
    internal = ARCHITECTURES[name]
    contents = (ROOT / PATHS[internal]).read_bytes()
    fingerprint = config["trusted_checkpoints"][internal]["sha256"]
    if hashlib.sha256(contents).hexdigest() != fingerprint:
        raise ValueError(f"Untrusted checkpoint bytes for {name}")
    engine = Logos(internal, load(io.BytesIO(contents), trusted=True), config["sensory_permutation_seed"])
    engine.checkpoint_sha = fingerprint
    return engine


def bypass(memory, cues, threshold):
    return {"forwarded": cues.copy(), "accepted": np.zeros(len(cues), dtype=bool)}


def association_scope(stream, enabled):
    if stream.name == "TRINITY":
        return nullcontext() if enabled else patch.object(trinity.p3, "gate", bypass)
    return patch.object(stream.b, "use_memory", bool(enabled and stream.b.use_memory))


def protected(engine):
    b = engine.parent
    if engine.name == "TRINITY":
        return state_digest((b.W, b.encoder, b.memory, b.pca_c, b.pca_e, b.fusion, b.learner))
    return state_digest((b.plastic_state(), b.encoder, b.feature_map, b.code))


class NativeEncoder:
    def __init__(self, engine):
        self.engine = engine
        self.snapshots = {}
        self.features = {}

    def fresh(self):
        return Stream(self.engine.name, self.engine.parent, self.engine.perm)

    @staticmethod
    def send(stream, observations, association):
        with association_scope(stream, association):
            for token in observations:
                for digit in token:
                    stream.observe(digit)

    def snapshot(self, prefix, association):
        key = association, prefix
        if key not in self.snapshots:
            preceding = next((prefix[:i] for i in range(len(prefix)-1, 0, -1)
                              if (association, prefix[:i]) in self.snapshots), ())
            if preceding:
                stream = deepcopy(self.snapshots[association, preceding])
            else:
                stream = self.fresh()
            self.send(stream, prefix[len(preceding):], association)
            if len(self.snapshots) >= 64:
                self.snapshots.pop(next(iter(self.snapshots)))
            self.snapshots[key] = stream
        return self.snapshots[key]

    def features_at(self, observations, association=True):
        key = association, observations
        if key not in self.features:
            prefix = observations[:-1]
            if prefix and all(token[2] < 2 and payload(token) < 2 for token in prefix):
                stream = deepcopy(self.snapshot(prefix, association))
                tokens = observations[-1:]
            else:
                stream = self.fresh()
                tokens = observations
            self.send(stream, tokens, association)
            self.features[key] = {"native": stream.native, "compressed": stream.p,
                                  "chronos": np.asarray(stream.telemetry["chronos"]),
                                  "equinox": np.asarray(stream.telemetry["equinox"])}
        return self.features[key]


class Reservoir:
    """Fixed multiscale linear recurrent baseline with identical event digits."""

    def __init__(self, seed=829):
        rng = np.random.default_rng(seed)
        self.transformations = tuple(radius * np.linalg.qr(rng.normal(size=(8, 8)))[0]
                                     for radius in (.86, .97, .995))
        self.codes = rng.normal(size=(4, 24))

    def features_at(self, observations, association=True):
        states = np.zeros((3, 8))
        for item in observations:
            for digit in item:
                states = np.stack([state @ f for state, f in zip(states, self.transformations, strict=True)])
                states += self.codes[digit].reshape(3, 8)
        return {"native": states.ravel()}


class Decoder:
    def __init__(self, encoder, mode="native", association=True):
        self.encoder, self.mode, self.association = encoder, mode, association
        self.temporal, self.object_head = None, None

    def fit(self, tick):
        if self.encoder is None:
            return self
        x, targets = [], []
        if self.mode == "cached_cue":
            for label in range(2):
                x.append(self.features((event(CUE, label),)))
                targets.append(label)
        else:
            shuffled = np.random.default_rng(261)
            for delay in DELAYS:
                tick()
                for style in ("0", "1"):
                    for source in range(OBJECTS):
                        # Shuffle actual cue histories within matched delay, filler
                        # and current-object blocks, keeping every target once.
                        order = shuffled.permutation(2) if self.mode == "shuffled" else (0, 1)
                        for label, donor in enumerate(order):
                            x.append(self.features(prompt(int(donor), source, delay, style)))
                            targets.append(label)
        self.temporal = SymbolReadout(x, targets, 2)
        feature = "native" if self.mode in ("reset", "shuffled", "cached_cue") else self.mode
        objects = [self.encoder.features_at((event(OBJECT, i),), self.association)[feature]
                   for i in range(OBJECTS)]
        self.object_head = SymbolReadout(objects, list(range(OBJECTS)), OBJECTS)
        return self

    def features(self, observations):
        sample = observations[-1:] if self.mode == "reset" else observations
        feature = "native" if self.mode in ("reset", "shuffled", "cached_cue") else self.mode
        return self.encoder.features_at(sample, self.association)[feature]

    def decode(self, observations, donor=0, current_only=False):
        if self.mode == "shuffled":
            observations = (event(CUE, donor), *observations[1:])
        if observations[0][0] == ERASED or current_only:
            cue = np.array([.5, .5])
        elif self.encoder is not None:
            # The optional external cache stores a cue-time neural readout.
            supplied = observations[:1] if self.mode == "cached_cue" else observations
            cue = self.temporal.scores(self.features(supplied))
        else:
            remembered = next((payload(token) for token in reversed(observations) if token[0] == CUE), None)
            cue = np.full(2, .5) if remembered is None else np.eye(2)[remembered]
        return cue, self.object_scores(observations[-1])

    def object_scores(self, observed):
        if observed[0] != OBJECT:
            return np.full(OBJECTS, 1/OBJECTS)
        if self.object_head is None:
            return np.eye(OBJECTS)[payload(observed)]
        return self.object_head.scores(self.features((observed,)))

    @property
    def counts(self):
        if self.temporal is None:
            return 0, 0, 0
        return self.temporal.mean.size, self.temporal.weights.size, self.object_head.weights.size

    def digest(self):
        return state_digest((self.temporal, self.object_head))
