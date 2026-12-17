"""Bounded, model-agnostic mechanisms investigated by GCB-1."""

from dataclasses import dataclass
from math import log

import numpy as np

from .composition import TransitionModel, imagine, select

SYMBOLS = 4


def posterior(views, channels, classes=SYMBOLS):
    """Independent symmetric categorical decoder; None is an explicit erasure."""
    logp = np.zeros(classes)
    for observed, error in zip(views, channels, strict=True):
        if observed is None:
            continue
        if not 0 <= error <= 1 or observed not in range(classes):
            raise ValueError("Invalid observation or channel")
        likelihood = np.full(classes, error/(classes-1))
        likelihood[observed] = 1-error
        logp += np.log(np.maximum(likelihood, 1e-12))
    p = np.exp(logp-max(logp))
    return p/p.sum()


def uncertainty(p):
    p = np.asarray(p)
    return float(-np.sum(p*np.log(np.maximum(p,1e-12)))/log(len(p)))


class RankedMemory:
    """Bounded latest-value store. Counts are separate lightweight metadata."""

    def __init__(self, keys, capacity, arm, weights=(0., 1., 0.)):
        if not 1 <= capacity <= keys:
            raise ValueError("Invalid memory capacity")
        self.capacity, self.arm = capacity, arm
        self.weights = np.asarray(weights)
        self.count = np.zeros(keys, dtype=np.int16)
        self.items = {}
        self.clock = 0

    @staticmethod
    def features(count, position):
        return np.array([1., np.log1p(count), position])

    def observe(self, key, value):
        self.clock += 1
        self.count[key] += 1
        before = tuple(self.items)
        if self.arm == "periodic" and self.clock % 2 == 0:
            return False, None, before, before
        if key in self.items:
            del self.items[key]
        evicted = None
        if len(self.items) == self.capacity:
            if self.arm in ("fifo", "periodic"):
                evicted = next(iter(self.items))
            else:
                def priority(item, position):
                    if self.arm == "novelty":
                        return -float(self.count[item])
                    return float(self.features(self.count[item], position/40) @ self.weights)
                evicted = min(self.items, key=lambda item: (priority(item,self.items[item][1]), self.items[item][1]))
                if priority(key,self.clock) < priority(evicted,self.items[evicted][1]):
                    return False, None, before, before
            del self.items[evicted]
        self.items[key] = (value,self.clock)
        return True,evicted,before,tuple(self.items)

    def recall(self, key):
        item = self.items.get(key)
        return None if item is None else item[0]

    def fork(self):
        result = RankedMemory(len(self.count),self.capacity,self.arm,self.weights.copy())
        result.count = self.count.copy()
        result.items = self.items.copy()
        result.clock = self.clock
        return result


@dataclass(frozen=True)
class Trigger:
    requested: bool
    uncertain_cells: int
    threshold: int


def trigger(counts, opportunity, remaining, threshold):
    """A predeclared compute policy driven by model support, not true outcomes."""
    count = int(np.count_nonzero(np.asarray(counts) < 1))
    return Trigger(bool(opportunity and remaining > 0 and count >= threshold),count,threshold)


class CognitiveSession:
    """Small in-process session for clean event IDs and learned transitions."""

    def __init__(self, objects=12, capacity=4, transition_family="graph"):
        self.objects, self.capacity, self.family = objects, capacity, transition_family
        self.model = None
        self.reset()

    def reset(self):
        self.memory = RankedMemory(self.objects,self.capacity,"fifo")
        self.events = []
        self.goal = None

    def observe(self,key,value):
        outcome = self.memory.observe(key,value)
        self.events.append(("observe",key,value,*outcome[:2]))
        return outcome

    def learn(self,observed_edges):
        self.model = TransitionModel(observed_edges,self.objects,self.family)

    def recall(self,key):
        return self.memory.recall(key)

    def imagine(self,belief,horizon):
        if self.model is None:
            raise ValueError("Learn a model before imagining")
        return imagine(self.model,belief,horizon)

    def set_goal(self,goal):
        if goal not in range(self.objects):
            raise ValueError("Invalid goal")
        self.goal = goal

    def plan(self,belief,horizon):
        if self.goal is None:
            raise ValueError("Set a goal before planning")
        return select(self.imagine(belief,horizon),self.goal)

    def replay(self,mode,source,actions,rng):
        if self.model is None:
            raise ValueError("Learn a model before replay")
        return self.model.sample(mode,source,actions,rng)

    def inspect(self):
        return {"goal":self.goal,"keys":tuple(self.memory.items),"capacity":self.capacity}

    def trace(self):
        return tuple(self.events)
