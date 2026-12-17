"""Controlled four-symbol environment and privileged evaluation fixtures.

Only the environment, scenario designer and isolated oracle use the rule.
"""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from src.cognition.planning import Prediction, enumerate_trajectories

SYMBOLS = tuple(range(4))


def transition(history, action):
    old, middle, current = history
    return (current + old + 1 + action * (1 + middle % 2)) % 4


def execute(history, actions):
    outcomes = []
    for action in actions:
        symbol = transition(history, action)
        outcomes.append(symbol)
        history = (*history[1:], symbol)
    return tuple(outcomes)


def training_episodes(seed, count, length):
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(count):
        initial = tuple(map(int, rng.integers(4, size=3)))
        actions = tuple(map(int, rng.integers(2, size=length - 1)))
        outcomes = execute(initial, actions[2:])
        episodes.append({"symbols": [*initial, *outcomes], "actions": list(actions)})
    return episodes


@dataclass(frozen=True)
class Scenario:
    id: str
    group: str
    condition: str
    history: tuple[int, ...]
    goal: int
    probe_actions: tuple[int, ...]


class Oracle:
    """Privileged evaluator. Its state and predictions never enter learned search."""

    @staticmethod
    def step(history, action):
        symbol = transition(history, action)
        return (*history[1:], symbol), Prediction(symbol, tuple(float(s == symbol) for s in SYMBOLS))

    def candidates(self, history, horizon):
        return tuple(enumerate_trajectories(self.step, history, horizon))


def answers(candidates, goal, horizon):
    return tuple(item.actions for item in candidates
                 if len(item.actions) <= horizon and item.predictions[-1].symbol == goal)


def fixtures(seed, pairs, basics_per_stratum):
    """Choose held-out queries before fitting, using only the evaluator's oracle."""
    rng = np.random.default_rng(seed)
    histories = tuple(product(SYMBOLS, repeat=3))
    oracle = Oracle()
    goals = {}
    for history in histories:
        candidates = oracle.candidates(history, 8)
        for goal in SYMBOLS:
            if goal != history[-1]:
                goals[history, goal] = answers(candidates, goal, 8)
    basic = {name: [] for name in ("one_step", "three_step", "unreachable")}
    by_context = {}
    by_goal_and_recent = {}
    for (history, goal), plans in goals.items():
        minimum = len(plans[0]) if plans else None
        for depth, name in ((1, "one_step"), (3, "three_step"), (None, "unreachable")):
            if depth == minimum:
                basic[name].append((history, goal))
        first = {plan[0] for plan in plans if len(plan) <= 2}
        if len(first) == 1:
            by_context.setdefault(history, []).append((goal, first, minimum))
            if minimum == 2:
                by_goal_and_recent.setdefault((history[1:], goal), []).append((history, first))

    temporal = [[(h1, goal), (h2, goal)]
                for (_, goal), items in by_goal_and_recent.items()
                for (h1, a1), (h2, a2) in combinations(items, 2) if a1 != a2]
    switches = [[(history, g1), (history, g2)]
                for history, items in by_context.items()
                for (g1, a1, d1), (g2, a2, d2) in combinations(items, 2)
                if a1 != a2 and max(d1, d2) == 2]

    def sample(population, count):
        return [population[index] for index in rng.choice(len(population), count, replace=False)]

    groups = [("basic", [[item] for stratum in basic.values()
                        for item in sample(stratum, basics_per_stratum)]),
              ("temporal", sample(temporal, pairs)),
              ("switch", sample(switches, pairs))]
    scenarios = []
    for condition, items in groups:
        for index, queries in enumerate(items):
            group = f"{seed}-{condition}-{index:02d}"
            probe = tuple(map(int, rng.integers(2, size=8)))
            for member, (history, goal) in enumerate(queries):
                scenarios.append(Scenario(f"{group}-{member}", group, condition, history, goal, probe))
    return scenarios

