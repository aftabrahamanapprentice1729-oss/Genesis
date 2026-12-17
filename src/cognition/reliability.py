"""Batched LOGOS rollout, bounded symbol branching and held-out calibration."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.architectures.trinity import quadratic_features

EPS = 1e-9
UNIFORM = np.full(4, 0.25)


def probabilities(scores, temperature=1.0):
    logits = np.log(np.maximum(scores, EPS)) / temperature
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.maximum(p, EPS))).sum(axis=-1) / np.log(4)


def temperature_fit(scores, targets):
    grid = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0)
    index = np.arange(len(targets)), targets
    return min(grid, key=lambda t: (-np.log(probabilities(scores, t)[index]).mean(), abs(t - 1)))


class LatentBatch:
    """Vectorize the existing LOGOS heads and conditional affine transitions."""

    def __init__(self, model, quadratic=True):
        self.model = model
        self.quadratic = quadratic

    def scores(self, state, action):
        head = self.model.head[action]
        features = head.features(quadratic_features(state) if self.quadratic else state)
        y = np.maximum(features @ head.W[:-1] + head.W[-1], 1e-6)
        return y / y.sum(axis=-1, keepdims=True)

    def advance(self, state, symbol):
        w = self.model.W[symbol]
        raw = np.einsum("ni,nij->nj", state, w[:, :-1]) + w[:, -1]
        return np.clip(raw, -8, 8), (np.abs(raw) > 8).sum(axis=-1)


class CountsBatch:
    def __init__(self, model):
        self.model = model

    def scores(self, state, action):
        m = self.model
        count = m.current_counts[state[:, -1], action]
        if m.history:
            direct = m.history_counts[(*state.T, action)]
            count = np.where(direct.any(axis=-1, keepdims=True), direct, count)
        total = count.sum(axis=-1, keepdims=True)
        return np.divide(count, total, out=np.broadcast_to(UNIFORM, count.shape).copy(), where=total != 0)

    def advance(self, state, symbol):
        return np.column_stack((state[:, 1:], symbol)), np.zeros(len(state), dtype=int)


def action_scores(model, states, temperature=None):
    # The two actions are adjacent for each prefix, in lexicographic order.
    values = np.stack([model.scores(states, a) for a in (0, 1)], axis=1)
    return values if temperature is None else probabilities(values, temperature)


@dataclass
class Level:
    outcomes: np.ndarray
    uncertainty: np.ndarray
    retained: np.ndarray
    latent: np.ndarray
    clipped: np.ndarray


@dataclass
class Tree:
    levels: list[Level]
    state_evaluations: tuple[int, ...]
    layer_seconds: tuple[float, ...]

    def path(self, length, index):
        return [(level, index >> (length - depth))
                for depth, level in enumerate(self.levels[:length], 1)]


def imagine(model, initial, horizon, width=1, temperature=None):
    """For each action prefix keep the modal state or two weighted symbol paths.

    Branch marginals include the pruned mass with a uniform outcome convention.
    Retained mass is an explicit diagnostic, and is never reported as confidence.
    """
    if not 1 <= horizon <= 8 or width not in (1, 2):
        raise ValueError("Expected horizon in 1..8 and branch width 1 or 2")
    states = np.asarray(initial)[None, None, :]
    weights = np.ones((1, 1))
    cumulative_entropy = np.zeros(1)
    levels, evaluations, wall = [], [], []
    for depth in range(1, horizon + 1):
        start = perf_counter()
        prefix_count, parent_width, dim = states.shape
        scores = action_scores(model, states.reshape(-1, dim), temperature)
        scores = scores.reshape(prefix_count, parent_width, 2, 4).transpose(0, 2, 1, 3)
        scores = scores.reshape(-1, parent_width, 4)
        parents = np.repeat(states, 2, axis=0)
        evaluations.append(2 * prefix_count * parent_width)
        if width == 1:
            outcome = scores[:, 0]
            modal = outcome.argmax(-1)
            following, clipped = model.advance(parents[:, 0], modal)
            states = following[:, None, :]
            retained = np.ones(len(states))
        else:
            mass = scores * np.repeat(weights, 2, axis=0)[:, :, None]
            outcome = mass.sum(axis=1) + (1 - mass.sum(axis=(1, 2)))[:, None] * UNIFORM
            flat = mass.reshape(len(mass), -1)
            top = np.argsort(-flat, axis=-1, kind="stable")[:, :width]
            weights = np.take_along_axis(flat, top, axis=-1)
            preceding = np.take_along_axis(parents, (top // 4)[:, :, None], axis=1)
            states, clipped_branches = model.advance(preceding.reshape(-1, dim), (top % 4).ravel())
            states = states.reshape(-1, width, dim)
            following = states[:, 0]
            clipped = clipped_branches.reshape(-1, width)[:, 0]
            retained = np.clip(weights.sum(axis=1), 0, 1)
        cumulative_entropy = np.repeat(cumulative_entropy, 2) + entropy(outcome)
        uncertainty = (cumulative_entropy / depth + 1 - retained) / (2 if width == 2 else 1)
        levels.append(Level(outcome, uncertainty, retained, following, clipped))
        wall.append(perf_counter() - start)
    return Tree(levels, tuple(evaluations), tuple(wall))


def actions_for(length, index):
    return tuple((index >> shift) & 1 for shift in range(length - 1, -1, -1))


@dataclass(frozen=True)
class Selection:
    length: int
    index: int
    estimate: float
    uncertainty: float
    objective: float
    predicted: tuple[int, ...]

    @property
    def actions(self):
        return actions_for(self.length, self.index)


def select(tree, goal, horizon, calibration=None, penalty=0.0, cost=0.0):
    winner = None
    for length, level in enumerate(tree.levels[:horizon], 1):
        estimate = level.outcomes[:, goal]
        if calibration is not None:
            estimate = calibration(estimate, length)
        objective = estimate - penalty * level.uncertainty - cost * length
        index = int(objective.argmax())
        if winner is None or objective[index] > winner.objective:
            predicted = tuple(int(part.outcomes[i].argmax()) for part, i in tree.path(length, index))
            winner = Selection(length, index, float(estimate[index]), float(level.uncertainty[index]),
                               float(objective[index]), predicted)
    if winner is None:
        raise ValueError("Search requires at least one level")
    return winner


def sigmoid(logit):
    return 1 / (1 + np.exp(-np.clip(logit, -32, 32)))


class OutcomeCalibration:
    """Logistic calibration of terminal goal confidence and action length."""

    @staticmethod
    def features(scores, lengths):
        p, depth = np.broadcast_arrays(np.clip(scores, 1e-6, 1 - 1e-6), lengths)
        return np.stack((np.log(p / (1 - p)), depth / 8, np.ones_like(p)), axis=-1)

    def __init__(self, scores, lengths, targets):
        x = self.features(scores, lengths)
        weights = np.zeros(3)
        penalty = np.diag((0.01, 0.01, 1e-5))
        for _ in range(20):
            p = sigmoid(x @ weights)
            gradient = x.T @ (p - targets) / len(x) + penalty @ weights
            hessian = (x.T * (p * (1 - p))) @ x / len(x) + penalty
            delta = np.linalg.solve(hessian, gradient)
            weights -= delta
            if np.linalg.norm(delta) < 1e-8:
                break
        self.weights = weights

    def __call__(self, score, length):
        return sigmoid(self.features(score, length) @ self.weights)


def binary_metrics(probabilities, targets):
    p = np.asarray(probabilities)
    y = np.asarray(targets, dtype=float)
    clipped = np.clip(p, EPS, 1 - EPS)
    bins = np.minimum((p * 10).astype(int), 9)
    error = 0.0
    for b in np.unique(bins):
        member = bins == b
        error += member.mean() * abs(p[member].mean() - y[member].mean())
    return {"brier": float(np.mean((p - y) ** 2)),
            "nll": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))),
            "ece": float(error)}
