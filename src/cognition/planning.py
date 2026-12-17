"""Bounded, open-loop goal search over a supplied one-step predictor."""

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable

import numpy as np

from .logos import ids

ACTIONS = (0, 1)


@dataclass(frozen=True)
class Prediction:
    symbol: int
    scores: tuple[float, ...]
    latent: tuple[float, ...] | None = None
    clipped: int | None = None


@dataclass(frozen=True)
class Trajectory:
    actions: tuple[int, ...]
    predictions: tuple[Prediction, ...] = ()

    def score(self, goal):
        return self.predictions[-1].scores[goal] if self.predictions else None


@dataclass(frozen=True)
class Search:
    selected: Trajectory
    candidates: tuple[Trajectory, ...]
    criterion: str


# The state is private to the predictor. The planner receives neither an
# environment nor an observation source.
Step = Callable[[Any, int], tuple[Any, Prediction]]


def validate_horizon(horizon):
    if type(horizon) is not int or not 1 <= horizon <= 8:
        raise ValueError("Planning horizon must be an integer in 1..8")


def action_sequences(horizon):
    validate_horizon(horizon)
    for length in range(1, horizon + 1):
        yield from product(ACTIONS, repeat=length)


def rollout(step: Step, state, actions):
    actions = tuple(ids(actions, len(ACTIONS)))
    if not actions:
        raise ValueError("Rollout requires at least one action")
    predictions = []
    for action in actions:
        state, prediction = step(state, action)
        predictions.append(prediction)
    return Trajectory(actions, tuple(predictions))


def enumerate_trajectories(step: Step, state, horizon):
    """Enumerate all nonempty prefixes, sharing computation at common nodes."""
    nodes = {(): (state, ())}
    for actions in action_sequences(horizon):
        previous, predictions = nodes[actions[:-1]]
        following, prediction = step(previous, actions[-1])
        predictions = (*predictions, prediction)
        nodes[actions] = following, predictions
        yield Trajectory(actions, predictions)


def choose(candidates, goal):
    goal = ids([goal], 4)[0]
    candidates = tuple(candidates)
    selected = min(candidates, key=lambda item: (-item.score(goal), len(item.actions), item.actions))
    return Search(selected, candidates, "max_terminal_goal_score_then_shortest_then_lexicographic")


def greedy(step: Step, state, goal, horizon):
    """Compare only the next action at each imagined state with the same budget."""
    goal = ids([goal], 4)[0]
    validate_horizon(horizon)
    selected = Trajectory(())
    candidates = []
    for _ in range(horizon):
        trials = []
        for action in ACTIONS:
            following, prediction = step(state, action)
            trial = Trajectory((*selected.actions, action), (*selected.predictions, prediction))
            trials.append((trial, following))
            candidates.append(trial)
        selected, state = min(trials, key=lambda pair: (-pair[0].score(goal), pair[0].actions))
        if selected.predictions[-1].symbol == goal:
            break
    return Search(selected, tuple(candidates), "max_one_step_goal_score_then_lexicographic_stop_on_modal_goal")


def random_plan(rng, horizon):
    actions = tuple(action_sequences(horizon))
    plan = Trajectory(actions[int(rng.integers(len(actions)))])
    return Search(plan, (plan,), "uniform_over_all_nonempty_bounded_sequences")


def logos_step(model):
    """Use the fitted LOGOS heads and affine dynamics without sensory feedback."""
    def step(state, action):
        scores = model.probs(state, action)
        symbol = int(scores.argmax())
        following, clipped = model.advance(state, symbol)
        return following, Prediction(symbol, tuple(scores), tuple(following), clipped)
    return step


class CountTransitions:
    """Matched learned categorical control with optional three-event history."""

    def __init__(self, episodes, history):
        self.history = bool(history)
        self.current_counts = np.zeros((4, 2, 4), dtype=np.int64)
        self.history_counts = np.zeros((4, 4, 4, 2, 4), dtype=np.int64) if history else None
        for episode in episodes:
            symbols, actions = episode["symbols"], episode["actions"]
            for i in range(2, len(actions)):
                self.current_counts[symbols[i], actions[i], symbols[i + 1]] += 1
                if history:
                    context = tuple(symbols[i - 2:i + 1])
                    self.history_counts[(*context, actions[i], symbols[i + 1])] += 1
        self.current_counts.flags.writeable = False
        if history:
            self.history_counts.flags.writeable = False

    def initial(self, observations):
        return tuple(observations[-3:] if self.history else observations[-1:])

    def step(self, state, action):
        counts = self.current_counts[state[-1], action]
        if self.history:
            historical = self.history_counts[(*state, action)]
            if historical.any():
                counts = historical
        total = counts.sum()
        scores = counts / total if total else np.full(4, 0.25)
        symbol = int(scores.argmax())
        return (*state[1:], symbol), Prediction(symbol, tuple(scores))
