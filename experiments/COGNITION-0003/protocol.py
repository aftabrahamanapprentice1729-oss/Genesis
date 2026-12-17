"""SOPHIA validation, diagnostics and closed-loop benchmark protocol."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from time import perf_counter

import numpy as np

from src.cognition.planning import action_sequences, greedy, random_plan, Prediction
from src.cognition.reliability import (
    OutcomeCalibration, actions_for, imagine, probabilities, select, temperature_fit,
)


def key_for(value):
    return int.from_bytes(sha256(str(value).encode()).digest()[:4], "big")


def partitions(split, scenarios, config):
    """Partition validation by initial triple before observing any outcome."""
    held_out = {q.history for q in scenarios}
    pool = sorted(set(product(range(4), repeat=3)) - held_out)
    rng = np.random.default_rng(split["calibration_seed"])
    shuffled = [pool[i] for i in rng.permutation(len(pool))]
    count = config["calibration_prompts"]
    train, remainder = shuffled[:count], shuffled[count:]
    tuning_random = np.random.default_rng(split["tuning_seed"])
    tuning = [remainder[i] for i in tuning_random.permutation(len(remainder))[:config["tuning_prompts"]]]

    def cases(histories, random, amount):
        output = []
        for history in histories:
            goals = [goal for goal in range(4) if goal != history[-1]]
            length = random.integers(1, 9, size=amount)
            plans = [tuple(map(int, random.integers(2, size=n))) for n in length]
            output.append((history, int(random.choice(goals)),
                           tuple(map(int, random.integers(2, size=8))), plans))
        return output

    return cases(train, rng, config["calibration_plans_per_prompt"]), cases(tuning, tuning_random, 0)


@dataclass
class Reliability:
    temperature: float
    modal: OutcomeCalibration
    branch: OutcomeCalibration
    uncertainty: float
    reliability: tuple[float, float]
    tuning_success: tuple[int, int, int]
    calibration_count: int
    seconds: float

    def options(self, variant):
        if variant == "calibrated":
            return self.modal, 0., 0.
        if variant == "uncertainty":
            return self.modal, self.uncertainty, 0.
        if variant == "branch":
            return self.branch, 0., 0.
        if variant in ("reliable", "receding"):
            penalty, cost = self.reliability
            return self.branch, penalty, cost
        return None, 0., 0.


def true_states(fit, history, outcomes, features=None):
    if features is not None:
        snapshots = features.stream((*history, *outcomes))[len(history)-1:]
        return fit.dynamics.model.encode(np.asarray([p for p, _ in snapshots])), snapshots
    return np.asarray([fit.initial((*history, *outcomes[:i])) for i in range(len(outcomes)+1)]), None


def calibrated_fit(fit, calibration, tune, world, configuration, tick, features=None):
    start = perf_counter()
    scores, labels = [], []
    for history, _, probe, _ in calibration:
        tick()
        outcomes = world.execute(history, probe)
        states, _ = true_states(fit, history, outcomes, features)
        scores.extend(fit.dynamics.scores(states[i:i+1], action)[0] for i, action in enumerate(probe))
        labels.extend(outcomes)
    temperature = temperature_fit(np.asarray(scores), np.asarray(labels))
    modal_rows, branch_rows = [], []
    for history, goal, _, plans in calibration:
        tick()
        state = fit.initial(history)
        modal = imagine(fit.dynamics, state, 8)
        branch = imagine(fit.dynamics, state, 8, width=2, temperature=temperature)
        for actions in plans:
            n = len(actions)
            index = int("".join(map(str, actions)), 2)
            actual = world.execute(history, actions)[-1] == goal
            modal_rows.append((modal.levels[n-1].outcomes[index, goal], n, actual))
            branch_rows.append((branch.levels[n-1].outcomes[index, goal], n, actual))
    modal_cal = OutcomeCalibration(*np.asarray(modal_rows).T)
    branch_cal = OutcomeCalibration(*np.asarray(branch_rows).T)
    penalties = configuration["uncertainty_penalties"]
    costs = configuration["action_costs"]
    modal_grid = {v: 0 for v in penalties}
    branch_grid = {(p, c): 0 for p in penalties for c in costs}
    for history, goal, _, _ in tune:
        tick()
        state = fit.initial(history)
        modal = imagine(fit.dynamics, state, 8)
        branch = imagine(fit.dynamics, state, 8, width=2, temperature=temperature)
        cache = {}

        def achieved(chosen):
            actions = chosen.actions
            if actions not in cache:
                cache[actions] = world.execute(history, actions)[-1] == goal
            return cache[actions]

        for horizon in configuration["tuning_horizons"]:
            for penalty in modal_grid:
                modal_grid[penalty] += achieved(select(modal, goal, horizon, modal_cal, penalty))
            for penalty, cost in branch_grid:
                branch_grid[penalty, cost] += achieved(select(branch, goal, horizon, branch_cal, penalty, cost))
    modal_penalty = max(modal_grid, key=modal_grid.get)
    branch_penalty = max(branch_grid, key=branch_grid.get)
    return Reliability(temperature, modal_cal, branch_cal, modal_penalty, branch_penalty,
                       (modal_grid[modal_penalty], branch_grid[branch_penalty],
                        len(tune)*len(configuration["tuning_horizons"])),
                       len(modal_rows), perf_counter()-start)


def diagnostic_rows(fit, features, scenario, tree, world, caps):
    actions = scenario.probe_actions
    actual = world.execute(scenario.history, actions)
    true, snapshots = true_states(fit, scenario.history, actual, features)
    key = int("".join(map(str, actions)), 2)
    probe = tree.path(len(actions), key)
    oracle_conditioned = true[0:1]
    for i, (action, observed, (level, index)) in enumerate(zip(actions, actual, probe, strict=True)):
        teacher = fit.dynamics.scores(true[i:i+1], action)[0]
        teacher_modal, oracle_modal = int(teacher.argmax()), int(level.outcomes[index].argmax())
        forced_scores = fit.dynamics.scores(oracle_conditioned, action)[0]
        oracle_conditioned, _ = fit.dynamics.advance(oracle_conditioned, np.array([observed]))
        is_latent = fit.ood_threshold is not None
        native_scores = fit.native_heads[action].probs(snapshots[i][1]) if snapshots is not None else None
        yield {
            "kind": "probe_step", "step": i+1, "actual_symbol": observed, "teacher_symbol": teacher_modal,
            "modal_symbol": oracle_modal, "teacher_correct": teacher_modal == observed,
            "modal_correct": oracle_modal == observed, "true_symbol_feedback_correct": int(forced_scores.argmax()) == observed,
            "native_teacher_correct": int(native_scores.argmax()) == observed if native_scores is not None else None,
            "teacher_top_score": float(teacher.max()), "modal_top_score": float(level.outcomes[index].max()),
            "teacher_multiclass_brier": float(np.square(teacher - np.eye(4)[observed]).sum()),
            "modal_multiclass_brier": float(np.square(level.outcomes[index] - np.eye(4)[observed]).sum()),
            "modal_latent_mse": float(np.mean((level.latent[index] - true[i+1])**2)) if is_latent else None,
            "true_symbol_feedback_mse": float(np.mean((oracle_conditioned[0] - true[i+1])**2)) if is_latent else None,
            "true_latent_ood": bool(np.linalg.norm(true[i+1]) > fit.ood_threshold) if is_latent else None,
            "imagined_latent_ood": bool(np.linalg.norm(level.latent[index]) > fit.ood_threshold) if is_latent else None,
            "clipped_coordinates": int(level.clipped[index]) if is_latent else None,
        }
    # Nested random candidate subsets isolate search breadth at a fixed horizon.
    # The random order depends only on the scenario, never on scores or outcomes.
    order = np.random.default_rng(key_for(scenario.id)).permutation(510)
    inventory = [(length, i, float(p[scenario.goal]), int(p.argmax()))
                 for length, level in enumerate(tree.levels, 1) for i, p in enumerate(level.outcomes)]
    for cap in caps:
        n, idx, score, modal = min((inventory[i] for i in order[:cap]),
                                   key=lambda item: (-item[2], item[0], item[1]))
        succeeded = world.execute(scenario.history, actions_for(n, idx))[-1] == scenario.goal
        comparison = probe[n-1]
        fixed_level, fixed_index = comparison
        fixed_actual = actual[n-1] == scenario.goal
        fixed_scores = fixed_level.outcomes[fixed_index]
        yield {
            "kind": "search_breadth", "step": None, "candidate_cap": cap, "selected_length": n,
            "goal_score": score, "predicted_goal": modal == scenario.goal, "actual_goal": succeeded,
            "false_goal_forecast": modal == scenario.goal and not succeeded,
            "fixed_same_length_score": float(fixed_scores[scenario.goal]),
            "fixed_same_length_false_goal_forecast": int(fixed_scores.argmax()) == scenario.goal and not fixed_actual,
            "fixed_same_length_actual_goal": fixed_actual,
        }


def greedy_selection(fit, state, goal, horizon):
    def step(current, action):
        scores = fit.dynamics.scores(current[None, :], action)[0]
        symbol = int(scores.argmax())
        following, _ = fit.dynamics.advance(current[None, :], np.array([symbol]))
        return following[0], Prediction(symbol, tuple(scores))
    return greedy(step, state, goal, horizon)


def recede(fit, reliability, history, goal, horizon, advance_environment, live=None, trace=False):
    """Plan, execute one action, then update from its observed outcome."""
    actions, actual, committed_predictions, replans = [], [], [], []
    candidates, state_evaluations, search_seconds, execution_seconds = 0, 0, 0.0, 0.0
    full_history = list(history)
    while len(actions) < horizon:
        remaining = horizon - len(actions)
        state = live.state() if live is not None else fit.initial(full_history)
        start = perf_counter()
        tree = imagine(fit.dynamics, state, remaining, width=2, temperature=reliability.temperature)
        picked = select(tree, goal, remaining, *reliability.options("receding"))
        search_seconds += perf_counter() - start
        start = perf_counter()
        observation = advance_environment(tuple(full_history[-3:]), picked.actions[0])
        actions.append(picked.actions[0])
        actual.append(observation)
        committed_predictions.append(picked.predicted[0])
        full_history.append(observation)
        if live is not None:
            live.observe(observation)
        execution_seconds += perf_counter() - start
        replans.append((tree if trace else None, picked, observation))
        candidates += sum(2**d for d in range(1, remaining+1))
        state_evaluations += sum(tree.state_evaluations)
        if observation == goal:
            break
    return {"actions": tuple(actions), "actual": tuple(actual), "predicted": tuple(committed_predictions),
            "replans": replans, "candidate_count": candidates, "state_evaluations": state_evaluations,
            "planning_calls": len(actions), "search_seconds": search_seconds,
            "execution_seconds": execution_seconds}
