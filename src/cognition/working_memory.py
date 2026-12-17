"""Optional bounded working memory for encoded observation streams."""

from dataclasses import dataclass

import numpy as np


def cosine(keys, query):
    keys = np.asarray(keys)
    query = np.asarray(query)
    denominators = np.linalg.norm(keys, axis=-1) * np.linalg.norm(query)
    return np.divide(keys @ query, denominators, out=np.zeros(len(keys)), where=denominators > 1e-12)


@dataclass(frozen=True)
class Retrieval:
    value: np.ndarray | None
    similarities: tuple[float, ...]
    slot: int | None


class PersistentState:
    """One bounded value, maintained across events while the learned gate closes."""

    def __init__(self, width):
        self.value = np.zeros(width)
        self.written = False
        self.writes = 0

    def update(self, value, gate):
        if not 0 <= gate <= 1:
            raise ValueError("A write gate must lie in [0, 1]")
        value = np.asarray(value)
        if value.shape != self.value.shape or not np.isfinite(value).all():
            raise ValueError("Invalid working-memory value")
        self.value = (1-gate)*self.value + gate*np.clip(value, -1, 1)
        self.written |= gate > 0
        self.writes += int(gate > 0)

    def retrieve(self):
        return self.value.copy() if self.written else None

    def fork(self):
        trial = PersistentState(self.value.size)
        trial.value = self.value.copy()
        trial.written = self.written
        trial.writes = self.writes
        return trial


class AssociativeStore:
    """Finite content-addressable key/value memory with FIFO eviction."""

    def __init__(self, capacity, key_width, value_width):
        if min(capacity, key_width, value_width) < 1:
            raise ValueError("Capacity and dimensions must be positive")
        self.keys = np.zeros((capacity, key_width))
        self.values = np.zeros((capacity, value_width))
        self.order = []

    def write(self, key, value):
        key, value = np.asarray(key), np.asarray(value)
        if (key.shape != self.keys.shape[1:] or value.shape != self.values.shape[1:] or
                not np.isfinite(key).all() or not np.isfinite(value).all() or not np.any(key)):
            raise ValueError("Invalid associative key or value")
        replaced = next((slot for slot in self.order if np.array_equal(self.keys[slot], key)), None)
        if replaced is not None:
            slot = replaced
            self.order.remove(slot)
        elif len(self.order) == len(self.keys):
            slot = self.order.pop(0)
        else:
            slot = next(i for i in range(len(self.keys)) if i not in self.order)
        self.keys[slot] = key
        self.values[slot] = np.clip(value, -1, 1)
        self.order.append(slot)
        return slot

    def retrieve(self, query, minimum=.05):
        if not self.order:
            return Retrieval(None, (), None)
        newest = self.order[::-1]
        scores = cosine(self.keys[newest], query)
        index = int(scores.argmax())
        if scores[index] < minimum:
            return Retrieval(None, tuple(map(float, scores)), None)
        slot = newest[index]
        return Retrieval(self.values[slot].copy(), tuple(map(float, scores)), slot)

    def fork(self):
        copy = AssociativeStore(len(self.keys), self.keys.shape[1], self.values.shape[1])
        copy.keys[:] = self.keys
        copy.values[:] = self.values
        copy.order = self.order.copy()
        return copy
