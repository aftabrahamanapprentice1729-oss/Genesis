"""A deterministic relay workbench. Its transition rules are evaluator-only."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from src.cognition.planning import action_sequences

OBJECTS = 12
ACTIONS = (0, 1)
DELAYS = (2, 4, 8, 16)
CUE, OBJECT, INTERVENING, ERASED = 1, 0, 2, 3


def event(role, payload=0):
    return role, payload // 4, payload % 4


def payload(token):
    return 4 * token[1] + token[2]


@dataclass(frozen=True)
class Episode:
    mode: int
    source: int
    actions: tuple[int, ...]
    outcomes: tuple[int, ...]

    def rows(self):
        return [(self.mode, source, action, target)
                for source, action, target in zip((self.source, *self.outcomes[:-1]), self.actions,
                                                  self.outcomes, strict=True)]


@dataclass(frozen=True)
class Query:
    id: str
    group: str
    phase: str
    composition: str
    mode: int
    source: int
    goal: int
    depth: int
    delay: int
    solutions: tuple[tuple[int, ...], ...]
    probes: tuple[tuple[int, ...], ...]


class Workbench:
    def __init__(self, seed):
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.routes = np.empty((2, 2, OBJECTS), dtype=int)
        for mode, action in product(range(2), ACTIONS):
            cycle = rng.permutation(OBJECTS)
            self.routes[mode, action, cycle] = np.roll(cycle, -1)
        self.routes.flags.writeable = False
        roots = rng.permutation(OBJECTS).tolist()
        self.roots = {key: tuple(roots[3*i:3*i+3]) for i, key in
                      enumerate(("training", "validation", "test", "dream"))}

    def transition(self, mode, source, action):
        if mode not in (0, 1) or source not in range(OBJECTS) or action not in ACTIONS:
            raise ValueError("Invalid relay transition")
        return int(self.routes[mode, action, source])

    def run(self, mode, source, actions):
        actions = tuple(actions)
        outcomes = []
        for action in actions:
            source = self.transition(mode, source, action)
            outcomes.append(source)
        return tuple(outcomes)

    def episode(self, mode, source, actions):
        return Episode(mode, source, tuple(actions), self.run(mode, source, actions))


def oracle_plan(world, mode, source, goal, horizon):
    """Privileged bounded search, used only by the evaluator."""
    evaluations = 0
    winner = None
    for actions in action_sequences(horizon):
        trace = world.run(mode, source, actions)
        evaluations += 1
        if winner is None and trace[-1] == goal:
            winner = actions, trace
    if winner is None:
        raise ValueError("The oracle found no valid solution")
    return *winner, evaluations


def experiences(world, seed):
    rng = np.random.default_rng(seed)
    atomic = [world.episode(mode, source, (action,))
              for mode, source, action in product(range(2), range(OBJECTS), ACTIONS)]
    ordered = [atomic[i] for i in rng.permutation(len(atomic))]
    compounds = [world.episode(mode, source, (action, action))
                 for mode, source, action in product(range(2), world.roots["training"], ACTIONS)]
    return ordered + [compounds[i] for i in rng.permutation(len(compounds))]


def paths(world, mode, source, horizon=4):
    shortest = {}
    for acts in action_sequences(horizon):
        goal = world.run(mode, source, acts)[-1]
        if goal != source:
            shortest.setdefault(goal, []).append(acts)
    return {g: tuple(a for a in plans if len(a) == len(plans[0])) for g, plans in shortest.items()}


def fixtures(world, seed, phase, count):
    rng = np.random.default_rng(seed)
    queries = []
    roots = world.roots["dream" if phase == "dream" else "test"]
    routes = {(m, s): paths(world, m, s) for m, s in product(range(2), roots)}
    conditions = ("familiar", "unseen-2", "unseen-3", "unseen-4")
    pools = {name: [] for name in conditions}
    for (mode, source), goals in routes.items():
        for goal, solutions in goals.items():
            n = len(solutions[0])
            same_action = [len(set(a)) == 1 for a in solutions]
            if n == 2 and all(same_action):
                pools["familiar"].append((mode, source, goal, solutions))
            elif n == 2 and not any(same_action):
                pools["unseen-2"].append((mode, source, goal, solutions))
            elif n in (3, 4):
                pools[f"unseen-{n}"].append((mode, source, goal, solutions))

    def sample(items, limit):
        return [items[i] for i in rng.permutation(len(items))[:limit]]

    def make(group, member, spec, stage, composition, delay):
        mode, source, goal, solutions = spec
        depth = len(solutions[0])
        valid = solutions[int(rng.integers(len(solutions)))]
        invalid = [a for a in product(ACTIONS, repeat=depth) if a not in solutions]
        alternative = invalid[int(rng.integers(len(invalid)))] if invalid else valid
        probes = (valid, alternative) if rng.integers(2) == 0 else (alternative, valid)
        return Query(f"{group}:{member}", group, stage, composition, mode, source, goal, depth,
                     delay, solutions, probes)

    for composition, pool in pools.items():
        if phase == "dream" and composition == "familiar":
            continue
        if len(pool) < count:
            raise ValueError(f"Seed {world.seed} supplies {len(pool)} fixtures for {phase}/{composition}")
        for i, spec in enumerate(sample(pool, count)):
            group = f"{seed}:{phase}:{composition}:{i}"
            queries.append(make(group, 0, spec, phase, composition, 4))
    if phase == "dream":
        return queries

    memory = []
    for source in roots:
        for goal, left in routes[0, source].items():
            right = routes[1, source].get(goal, ())
            if right and len(left[0]) == len(right[0]) == 2 and {p[0] for p in left}.isdisjoint(p[0] for p in right):
                memory.append(((0, source, goal, left), (1, source, goal, right)))
    if len(memory) < 2:
        raise ValueError(f"Seed {world.seed} supplies only {len(memory)} opposite-action memory pairs")
    memory_pairs = sample(memory, 2)
    for delay in DELAYS:
        for i, pair in enumerate(memory_pairs):
            group = f"{seed}:memory:{delay}:{i}"
            queries.extend(make(group, member, spec, "memory", "mode-pair", delay)
                           for member, spec in enumerate(pair))
    switches = []
    for (mode, source), goals in routes.items():
        for goal, left in goals.items():
            for other, right in goals.items():
                if (goal < other and len(left[0]) == len(right[0]) == 2 and
                        {p[0] for p in left}.isdisjoint(p[0] for p in right)):
                    switches.append(((mode, source, goal, left), (mode, source, other, right)))
    if len(switches) < count:
        raise ValueError(f"Seed {world.seed} supplies too few switch pairs")
    for i, pair in enumerate(sample(switches, count)):
        group = f"{seed}:switch:{i}"
        queries.extend(make(group, member, spec, "switch", "goal-pair", 4)
                       for member, spec in enumerate(pair))
    return queries


def prompt(mode, source, delay, style="test"):
    if style == "test":
        intervening = (event(INTERVENING, i % 2) for i in range(delay))
    elif style == "validation":
        intervening = (event(INTERVENING, 1 - i % 2) for i in range(delay))
    else:
        intervening = (event(INTERVENING, int(style)) for _ in range(delay))
    return (event(CUE, mode), *intervening, event(OBJECT, source))


def perturb(observations, variant, rng, corruption_rate=0.2):
    first, *fillers, last = observations
    if variant == "missing":
        first = event(ERASED)
    elif variant == "corrupted":
        if rng.random() < corruption_rate:
            first = event(CUE, 1-payload(first))
        if rng.random() < corruption_rate:
            raw = payload(last)
            candidates = [p for p in range(OBJECTS) if p != raw and
                          (p // 4 == raw // 4 or p % 4 == raw % 4)]
            last = event(OBJECT, int(rng.choice(candidates)))
    elif variant == "irrelevant":
        fillers = [event(INTERVENING, int(rng.integers(2, 16))) for _ in fillers]
    return first, *fillers, last


def validation_examples(world, seed, amount):
    rng = np.random.default_rng(seed)
    for _ in range(amount):
        source = int(rng.choice(world.roots["validation"]))
        mode = int(rng.integers(2))
        acts = tuple(map(int, rng.integers(2, size=rng.integers(1, 5))))
        yield mode, source, int(rng.choice(DELAYS)), acts
