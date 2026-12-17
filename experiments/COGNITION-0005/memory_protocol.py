"""MNEMOSYNE training, probes and observation adapters."""

from dataclasses import dataclass

import numpy as np

from noesis_world import CUE, ERASED, INTERVENING, OBJECT, OBJECTS, event, payload
from src.cognition.composition import SymbolReadout, normalize
from src.cognition.working_memory import AssociativeStore, PersistentState


def soft_cue(value, readout):
    return np.array([.5, .5]) if value is None else readout.scores(value)


class EventMemory:
    """Frame-aware write gate, bounded native values, and optional content keys."""

    def __init__(self, encoder, object_decoder, decay):
        self.encoder = encoder
        self.object_decoder = object_decoder
        self.decay = decay
        # Two possible cue frames. Filler payloads 8..15 are excluded here.
        events = ([(event(CUE, i), 1) for i in range(2)] +
                  [(event(OBJECT, i), 0) for i in range(8)] +
                  [(event(INTERVENING, i), 0) for i in range(4)] + [(event(ERASED), 0)])
        self.gates = {
            variant: SymbolReadout([self.feature(tokens, variant) for tokens, _ in events],
                                   [label for _, label in events], 2)
            for variant in ("frame_first", "frame_endpoint")
        }
        cue_values = np.array([self.feature(event(CUE, i)) for i in range(2)])
        self.mean = cue_values.mean(0)
        self.scale = np.maximum(cue_values.std(0), .05)
        self.readout = SymbolReadout([self.encode(x) for x in cue_values], [0, 1], 2)
        self.width = cue_values.shape[-1]
        self.gate_style = "frame_first"
        self.threshold = .5

    def feature(self, tokens, style="frame_endpoint"):
        digits = tokens[:1] if style == "frame_first" else tokens
        if self.encoder is None:
            return np.eye(4)[list(digits)].ravel()
        return self.encoder.features_at((digits,))["native"]

    def encode(self, x):
        return np.tanh((x-self.mean)/self.scale)

    def score_gate(self, tokens, style=None):
        style = self.gate_style if style is None else style
        return float(self.gates[style].scores(self.feature(tokens, style))[1])

    def gate_validation(self):
        # An independently specified validation vocabulary within the seen filler
        # range and with previously unused non-cue modes of presentation.
        cases = [(event(CUE, i), 1) for i in (0, 1)]
        cases += [(event(INTERVENING, i), 0) for i in range(4, 8)]
        cases += [(event(OBJECT, i), 0) for i in (8, 9, 10, 11)] + [(event(ERASED), 0)]
        records = []
        for style in self.gates:
            for cutoff in (.5, .75):
                correct = sum((self.score_gate(tokens, style) >= cutoff) == bool(label) for tokens, label in cases)
                records.append((style, cutoff, correct, len(cases)))
        # Stable ordering favors the role endpoint and the original .5 threshold on ties.
        self.gate_style, self.threshold, _, _ = max(records, key=lambda r: r[2])
        return records

    def value(self, tokens):
        return self.encode(self.feature(tokens))

    def scores(self, value):
        return soft_cue(value, self.readout)

    def key(self, item):
        return self.object_decoder.object_scores(event(OBJECT, item))

    def query(self, visible):
        digit_high, digit_low = visible
        matching = [p for p in range(OBJECTS)
                    if (digit_high is None or p//4 == digit_high) and (digit_low is None or p%4 == digit_low)]
        return np.mean([self.key(p) for p in matching], axis=0) if matching else np.full(OBJECTS, 1/OBJECTS)

    def replay(self, observations, arm, trace=False):
        state = PersistentState(self.width)
        log = []
        for tokens in observations:
            before = state.retrieve() if trace else None
            probability = self.score_gate(tokens)
            if arm in ("persistent", "associative_unkeyed"):
                gate = float(probability >= self.threshold)
            elif arm == "always_write":
                gate = 1.
            elif arm == "slow_decay":
                gate = 1.-self.decay
            else:
                raise ValueError("Unknown memory arm")
            state.update(self.value(tokens), gate)
            if trace:
                after = state.retrieve()
                log.append({"observation": tokens, "gate_score": probability, "gate": gate, "wrote": gate > 0,
                            "memory_before": None if before is None else before.tolist(),
                            "memory_after": None if after is None else after.tolist()})
        retained = state.retrieve()
        if arm == "associative_unkeyed" and retained is not None:
            store = AssociativeStore(1, 1, self.width)
            store.write([1.], retained)
            retained = store.retrieve([1.]).value
        return self.scores(retained), state, log

    def weights(self):
        return self.mean, self.scale, self.readout, self.gates, self.gate_style, self.threshold


class MemoryDecoder:
    """Expose a frozen memory read through the unchanged NOESIS belief interface."""

    def __init__(self, learned, arm):
        self.learned, self.arm = learned, arm
        self.counts = learned.object_decoder.counts

    def decode(self, observations, donor=0, current_only=False):
        scores, _, _ = self.learned.replay(observations, self.arm)
        return scores, self.object_scores(observations[-1])

    def object_scores(self, item):
        return self.learned.object_decoder.object_scores(item)


@dataclass(frozen=True)
class BindingTrial:
    seed: int
    trial: int
    load: int
    condition: str
    frames: tuple
    address: int
    visible_query: tuple
    target: int


def binding_trials(seed, loads):
    rng = np.random.default_rng(seed)
    for load in loads:
        for i in range(12):
            addresses = rng.choice(OBJECTS, size=load, replace=False).tolist()
            targets = rng.integers(2, size=load).tolist()
            # Relevance is chosen after generating every association.
            chosen = int(rng.integers(load))
            goal_address = addresses[chosen]
            intervening = tuple(event(INTERVENING, int(d)) for d in rng.integers(8, 16, size=8))
            frames = tuple((item, event(CUE, value)) for item, value in zip(addresses, targets, strict=True))
            noisy = tuple((None, distractor) for distractor in intervening)
            conflict = ((addresses[-1], event(CUE, 1-targets[-1])),)
            for condition in ("clean", "distractor", "conflict", "partial", "corrupted"):
                parts = frames + (noisy if condition != "clean" else ())
                expected = targets[chosen]
                if condition == "conflict":
                    # Latest write semantics for that address; all other older writes remain eligible.
                    parts = parts + conflict
                    expected ^= (chosen == len(addresses)-1)
                high, low = divmod(goal_address, 4)
                if condition == "partial":
                    visible = (None, low) if i % 2 else (high, None)
                elif condition == "corrupted":
                    visible = (high, (low+1) % 4)
                else:
                    visible = high, low
                yield BindingTrial(seed, i, load, condition, parts, goal_address, visible, expected)


def run_binding(memory, trial, family, trace=False):
    capacity = 8
    explicit = {}
    store = AssociativeStore(capacity, OBJECTS, memory.width)
    single = PersistentState(memory.width)
    value = None
    started_writes = 0
    slot_addresses, updates = {}, []
    for address, item in trial.frames:
        prior = [store.values[i].tolist() for i in store.order] if trace else None
        write_slot = None
        if family == "explicit_history":
            if address is not None:
                explicit.pop(address, None)
                explicit[address] = payload(item)
        elif memory.score_gate(item) >= memory.threshold:
            encoded = memory.value(item)
            if family == "associative" and address is not None:
                slot = store.write(memory.key(address), encoded)
                slot_addresses[slot] = address
                write_slot = slot
                started_writes += 1
            elif family == "single":
                single.update(encoded, 1.)
                started_writes += 1
        if trace:
            updates.append({"observed_address": address, "event": item, "write_gate_score": memory.score_gate(item),
                            "wrote": write_slot is not None, "slot": write_slot,
                            "retained_before": prior, "retained_after": [store.values[i].tolist() for i in store.order]})
    if family == "associative":
        retrieved = store.retrieve(memory.query(trial.visible_query))
        value = retrieved.value
        scores = memory.scores(value)
        similarity = max(retrieved.similarities, default=None)
        address = slot_addresses.get(retrieved.slot)
    elif family == "explicit_history":
        high, low = trial.visible_query
        address = next((k for k in reversed(explicit)
                        if (high is None or k//4 == high) and (low is None or k%4 == low)), None)
        candidate = explicit.get(address)
        scores = np.full(2, .5) if candidate is None else np.eye(2)[candidate]
        similarity = None
    else:
        value = single.retrieve()
        scores = memory.scores(value)
        similarity = None
        address = None
    result = {"prediction": int(scores.argmax()), "recall_correct": int(scores.argmax()) == trial.target,
            "write_count": len(explicit) if family == "explicit_history" else started_writes,
            "retained_slots": len(explicit) if family == "explicit_history" else len(store.order) if family == "associative" else int(single.written),
            "retrieval_similarity": similarity, "retrieved": value is not None if family != "explicit_history" else candidate is not None}
    result["retrieved_address"] = address
    result["item_correct"] = address == trial.address if family != "single" else None
    if trace:
        result["updates"] = updates
        if family == "associative":
            result.update(similarity_scores=list(retrieved.similarities),
                          query_vector=memory.query(trial.visible_query).tolist(),
                          retrieved_state=None if value is None else value.tolist())
    return result
