"""Frozen evaluator-side generators for GCB-1."""

from dataclasses import dataclass
from itertools import product

import numpy as np

OBJECTS=12


@dataclass(frozen=True)
class MemoryCase:
    id: str
    events: tuple
    query: int
    target: int
    family: str


def memory_cases(seed,n):
    rng=np.random.default_rng(seed)
    for i in range(n):
        weights=rng.dirichlet(np.full(OBJECTS,.65))
        keys=rng.choice(OBJECTS,size=32,p=weights)
        values=rng.integers(4,size=32)
        seen={int(k):int(v) for k,v in zip(keys,values,strict=True)}
        family="repeat" if i%2==0 else "uniform"
        support=np.array(list(seen))
        priority=np.array([sum(keys==k)**2 if family=="repeat" else 1 for k in support])
        query=int(rng.choice(support,p=priority/priority.sum()))
        yield MemoryCase(f"{seed}:mem:{i}",tuple(zip(map(int,keys),map(int,values),strict=True)),
                         query,seen[query],family)


def observed_digit(symbol,error,rng):
    if rng.random()<error:
        return int((symbol+rng.integers(1,4))%4)
    return symbol


def perception_cases(seed,n):
    rng=np.random.default_rng(seed)
    conditions={
        "clean": ((0.,)*5,0.,False),
        "low": ((.15,)*5,0.,False),
        "medium": ((.35,)*5,0.,False),
        "high": ((.60,)*5,0.,False),
        "partial": ((.15,)*5,.60,False),
        "missing": ((0.,)*5,1.,False),
        "drift": ((.05,.15,.35,.55,.65),0.,False),
        "conflict": ((.35,)*5,0.,True),
        "remapped": ((.15,)*5,0.,False),
    }
    for i in range(n):
        label=int(rng.integers(4))
        for condition,(rates,missing,conflict) in conditions.items():
            perm=tuple(map(int,rng.permutation(4))) if condition=="remapped" else (0,1,2,3)
            observed=[observed_digit(perm[label],r,rng) if rng.random()>=missing else None for r in rates]
            if conflict:
                observed[1]=(observed[0]+1)%4
            yield f"{seed}:per:{i}:{condition}",condition,label,tuple(observed),perm


class AlgebraWorld:
    """Second rule family: factorized group operations with a mode and two actions."""

    def __init__(self, seed, changed=False):
        rng=np.random.default_rng(seed)
        self.perm=rng.permutation(OBJECTS)
        self.inverse=np.argsort(self.perm)
        self.step=(1,4) if not changed else (2,5)

    def transition(self,mode,source,action):
        stride=self.step[action]
        return int(self.perm[(self.inverse[source]+(stride if mode==0 else -stride))%OBJECTS])

    def execute(self,mode,source,actions):
        visited=[]
        for action in actions:
            source=self.transition(mode,source,action)
            visited.append(source)
        return tuple(visited)

    def rows(self):
        return [(m,s,a,self.transition(m,s,a)) for m,s,a in product(range(2),range(OBJECTS),range(2))]
