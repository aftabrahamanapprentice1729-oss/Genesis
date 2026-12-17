#!/usr/bin/env python3
"""SOPHIA staged, checkpoint-backed cognitive reliability pilot."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from datetime import datetime
import importlib.util
import io
import json
from pathlib import Path
import platform
from statistics import mean
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent / "COGNITION-0002"
PREVIOUS_RUN = PREVIOUS / "results/20261217-004836-151199"
sys.path.insert(0, str(ROOT))

from src.checkpointing import load
from src.cognition.logos import Logos, PATHS, sha, state_digest
from src.cognition.planning import choose, random_plan
from src.cognition.reliability import actions_for, binary_metrics, imagine, probabilities, select

from models import FeatureRows, NativeFeatures, feature_rows, fit_control, fit_intervention, fit_native
from protocol import calibrated_fit, diagnostic_rows, greedy_selection, key_for, partitions, recede, true_states


def earlier(name):
    spec = importlib.util.spec_from_file_location(f"cognition_0002_{name}", PREVIOUS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


world = earlier("world")
capture = earlier("telemetry")
ARCHITECTURES = {"TRINITY-S": "TRINITY", "AEON": "AEON", "AEON-S2-K1": "AEON-S2-K1"}
CONTROLS = ("history", "current", "reservoir")
METHODS = (*ARCHITECTURES, *CONTROLS)
WINDOWS = ("native_window", "reset_current", "shuffled", "compressed_window", "native_uncompressed")
VARIANTS = ("calibrated", "uncertainty", "branch", "reliable")
STAGES = ("A_diagnosis", "B_memory", "C_reliability", "D_adaptive", "E_sample_efficiency")
SCHEMA = "genesis.cognition.planning/2"


class Deadline(Exception):
    pass


def verify_previous():
    expected = {"TRINITY-S": (29, 22), "AEON": (22, 14), "AEON-S2-K1": (25, 23), "history": (31, 31)}
    with (PREVIOUS_RUN / "summary.csv").open() as file:
        rows = {(r["method"], int(r["horizon"])): r for r in csv.DictReader(file) if r["condition"] == "all"}
    recorded = {}
    for name, targets in expected.items():
        for horizon, target in zip((4, 8), targets, strict=True):
            row = rows[name, horizon]
            if (int(row["reachable_successes"]), int(row["reachable"])) != (target, 32):
                raise ValueError(f"COGNITION-0002 evidence differs for {name} at H{horizon}")
            recorded[f"{name}/h{horizon}"] = float(row["reachable_success_rate"])
    return recorded


def file_hashes(config):
    return {name: sha(ROOT / PATHS[name]) for name in config["trusted_checkpoints"]}


def load_engine(name, config):
    internal = ARCHITECTURES[name]
    path = ROOT / PATHS[internal]
    fingerprint = config["trusted_checkpoints"][internal]["sha256"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != fingerprint:
        raise ValueError(f"Unexpected checkpoint bytes for {name}")
    engine = Logos(internal, load(io.BytesIO(data), trusted=True), config["sensory_permutation_seed"])
    engine.checkpoint_sha = fingerprint
    return engine


def protected(engine):
    b = engine.stream.b
    if engine.name == "TRINITY":
        return b.W, b.encoder, b.memory, b.pca_c, b.pca_e, b.fusion, b.learner
    return b.plastic_state(), b.encoder, b.feature_map, b.code


class Live:
    def __init__(self, engine, fit, history, recording=False):
        self.engine, self.fit, self.recording = engine, fit, recording
        engine.reset()
        self.events = []
        for item in history:
            self.observe(item)

    def observe(self, item):
        if self.recording:
            self.events.extend(capture.observe(self.engine, (item,)))
        else:
            self.engine.stream.observe(item)

    def state(self):
        return self.fit.dynamics.model.encode(self.engine.stream.p)


@dataclass
class Split:
    seeds: dict
    scenarios: list
    episodes: list
    truth: dict
    calibration: list
    tune: list
    engines: dict
    features: dict
    training: dict
    timings: dict
    fits: dict
    reliability: dict

    @property
    def seed(self):
        return self.seeds["scenario_seed"]


def prepare_split(seeds, config):
    scenarios = world.fixtures(seeds["scenario_seed"], config["paired_groups_per_condition"],
                               config["basic_scenarios_per_stratum"])
    calibration, tune = partitions(seeds, scenarios, config)
    length = config["training_symbols_per_episode"]
    episodes = world.training_episodes(seeds["training_seed"], max(config["experience_budgets"]) // (length-3), length)
    oracle = world.Oracle()
    truth = {}
    for q in scenarios:
        candidates = oracle.candidates(q.history, 8)
        for horizon in config["horizons"]:
            prefix = tuple(item for item in candidates if len(item.actions) <= horizon)
            solutions = world.answers(prefix, q.goal, horizon)
            truth[q.id, horizon] = (bool(solutions), len(solutions[0]) if solutions else None)
    return Split(seeds, scenarios, episodes, truth, calibration, tune, {}, {}, {}, {}, {}, {})


def avg(values):
    kept = [v for v in values if v is not None]
    return mean(kept) if kept else None


def grouped(rows, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in fields), []).append(row)
    return groups


def summaries(rows):
    sorts = ("stage", "method", "variant", "budget", "horizon", "condition")
    expanded = [piece for row in rows for piece in (row, {**row, "condition": "all"})]
    for key, items in sorted(grouped(expanded, sorts).items()):
        possible = [row for row in items if row["reachable"]]
        pairs = grouped([r for r in items if r["condition"] in ("temporal", "switch")
                         or "-temporal-" in r["scenario_id"] or "-switch-" in r["scenario_id"]],
                        ("task_seed", "scenario_group"))
        pairs = [pair for pair in pairs.values() if len(pair) == 2 and all(r["reachable"] for r in pair)]
        scored = [r for r in items if r["prediction_disagreement"] is not None]
        yield {
            **dict(zip(sorts, key)), "queries": len(items), "reachable": len(possible),
            "reachable_successes": sum(row["actual_success"] for row in possible),
            "reachable_goal_rate": avg([row["actual_success"] for row in possible]),
            "complete_reachable_pairs": len(pairs),
            "successful_pairs": sum(all(r["actual_success"] for r in pair) for pair in pairs),
            "pair_success_rate": avg([all(r["actual_success"] for r in pair) for pair in pairs]),
            **{metric: avg([r[metric] for r in items]) for metric in (
                "prediction_disagreement", "modal_disagreement", "step_accuracy", "probe_step_accuracy",
                "recall_correct", "ood_fraction", "plan_length", "candidate_count", "state_evaluations",
                "planning_calls", "observations", "search_seconds", "execution_seconds", "fit_seconds",
                "feature_seconds", "calibration_fit_seconds", "recovered_open_failure", "actual_success")},
            "prediction_count": len(scored),
            "task_splits": len({r["task_seed"] for r in items}),
            "brain_individuals": len({r["checkpoint_sha256"] for r in items if r["checkpoint_sha256"]}),
        }


def paired(rows):
    keys = ("task_seed", "scenario_id", "horizon")
    by_query = grouped(rows, keys)
    for query, items in by_query.items():
        index = {(i["stage"], i["method"], i["variant"], i["budget"]): i for i in items}
        for row in items:
            stage, method, variant, budget = (row[k] for k in ("stage", "method", "variant", "budget"))
            if stage == STAGES[3]:
                references = [(STAGES[2], method, "reliable", 288)]
            elif stage == STAGES[2]:
                references = [(STAGES[0], method, "baseline", 288)]
                if variant == "reliable" and method in ARCHITECTURES:
                    references.append((stage, "history", "reliable", 288))
            elif stage == STAGES[1]:
                references = [(stage, method, "native_window", 288), (STAGES[0], "history", "baseline", 288),
                              (STAGES[0], "reservoir", "baseline", 288)]
            elif stage == STAGES[4]:
                references = [(stage, method, "baseline", 288)]
            elif method in ARCHITECTURES and variant == "baseline":
                references = [(stage, method, "greedy", 288), (stage, "history", "baseline", 288),
                              (stage, "current", "baseline", 288), (stage, "random", "random", 288),
                              (stage, "oracle", "oracle", 288)]
            else:
                references = []
            for ref in references:
                baseline = index.get(ref)
                if baseline is None or baseline is row:
                    continue
                yield {
                    **dict(zip(keys, query)), "condition": row["condition"], "reachable": row["reachable"],
                    "stage": stage, "method": method, "variant": variant, "budget": budget,
                    "baseline_stage": ref[0], "baseline_method": ref[1], "baseline_variant": ref[2],
                    "baseline_budget": ref[3], "actual_success": row["actual_success"],
                    "baseline_success": baseline["actual_success"],
                    **{f"delta_{k}": row[k]-baseline[k] if row[k] is not None and baseline[k] is not None else None
                       for k in ("actual_success", "prediction_disagreement", "modal_disagreement",
                                 "step_accuracy", "probe_step_accuracy", "recall_correct", "candidate_count",
                                 "state_evaluations", "observations", "search_seconds")},
                }


class Pilot:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.started = perf_counter()
        # Reserve time for final CSV and decision persistence.
        self.deadline = self.started + max(0, config["budget_seconds"] - 3)
        self.rows, self.diagnostics, self.calibration, self.integrity = [], [], [], []
        self.completed, self.trace_files = [], []
        self.blocks = [(stage, split["scenario_seed"]) for stage in STAGES for split in config["task_splits"]]
        self.fingerprints = {}
        self.earlier = {}
        self.splits = []
        self.baseline_digests, self.calibrated_digests, self.native_digests = {}, {}, {}

    def tick(self):
        if perf_counter() >= self.deadline:
            raise Deadline

    def json_file(self, name, payload, compact=False):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, allow_nan=False, indent=None if compact else 2) + "\n")
        temp.replace(path)

    def csv_file(self, name, records, minimum):
        path = self.output / name
        fields = list(dict.fromkeys([*minimum, *(key for row in records for key in row)]))
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for row in records:
                writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (tuple, list, dict)) else v
                                 for k, v in row.items()})
        temp.replace(path)

    def fits(self, split):
        train = split.episodes[:self.config["training_episodes"]]
        for name in METHODS:
            self.tick()
            if name in ARCHITECTURES:
                engine = load_engine(name, self.config)
                feature = NativeFeatures(engine)
                chunks = []
                started = perf_counter()
                for i in range(0, len(train), 3):
                    chunks.append(feature_rows(train[i:i+3], feature.stream, self.tick))
                    split.timings[name, (i+3)*24] = perf_counter() - started
                collected = FeatureRows(*(np.concatenate(parts) for parts in zip(
                    *(tuple(vars(chunk).values()) for chunk in chunks), strict=True)))
                split.engines[name], split.features[name], split.training[name] = engine, feature, collected
                split.fits[name] = fit_native(name, collected, feature)
            else:
                split.fits[name] = fit_control(name, train, self.config["comparison_width"], self.tick)

    def base(self, split, q, horizon, fit, stage, variant, budget):
        name = fit.name if fit else variant
        reachable, shortest = split.truth[q.id, horizon]
        engine = split.engines.get(name)
        recalled = fit.recall(q.history, key_for(q.group)) if fit else None
        return {
            "task_seed": split.seed, "training_seed": split.seeds["training_seed"],
            "scenario_id": q.id, "scenario_group": q.group, "condition": q.condition,
            "stage": stage, "method": name, "variant": variant, "budget": budget, "horizon": horizon,
            "reachable": reachable, "shortest_length": shortest, "history": q.history, "goal": q.goal,
            "checkpoint_sha256": engine.checkpoint_sha if engine else None,
            "brain_seed": self.config["trusted_checkpoints"][engine.name]["brain_seed"] if engine else None,
            "representation_width": fit.width if fit else None,
            "effective_projection_rank": fit.projection_rank if fit else None,
            "planning_parameters_or_count_cells": fit.weights if fit else None,
            "recalled_lag2": recalled, "recall_correct": recalled == q.history[0] if recalled is not None else None,
            "fit_seconds": fit.fit_seconds if fit else None,
            "feature_seconds": split.timings.get((name, budget)) if variant == "baseline" else None,
            "calibration_fit_seconds": None, "recovered_open_failure": None,
            "probe_step_accuracy": None, "ood_fraction": None,
            "probe_goal_score": None, "probe_actual_goal": None,
        }

    def record(self, row, actions, actual, predicted, estimate, flag, uncertainty, calls, observations,
               candidates, evaluations, planning, execution):
        success = actual[-1] == row["goal"]
        modal = predicted[-1] == row["goal"] if predicted else None
        self.rows.append({
            **row, "actions": actions, "actual_symbols": actual, "predicted_symbols": predicted,
            "plan_length": len(actions), "prediction_score": estimate, "estimated_uncertainty": uncertainty,
            "predicted_success": flag, "actual_success": success,
            "prediction_disagreement": flag != success if flag is not None else None,
            "modal_disagreement": modal != success if modal is not None else None,
            "step_accuracy": avg([p == y for p, y in zip(predicted, actual, strict=True)]) if predicted else None,
            "planning_calls": calls, "observations": observations, "candidate_count": candidates,
            "recorded_environment_observations": len(row["history"]) + len(actual),
            "state_evaluations": evaluations, "search_seconds": planning, "execution_seconds": execution,
        })
        if success and not row["reachable"]:
            raise AssertionError("Execution violates oracle reachability")

    def run_tree(self, split, q, fit, stage, variants, budget=288, diagnostics=False):
        state = fit.initial(q.history, key_for(q.group))
        maximum = max(self.config["horizons"])
        start = perf_counter()
        modal = imagine(fit.dynamics, state, maximum)
        modal_seconds = perf_counter() - start
        reliability = split.reliability.get(fit.name) if stage == STAGES[2] else None
        branch, branch_seconds = None, None
        if reliability is not None:
            start = perf_counter()
            branch = imagine(fit.dynamics, state, maximum, 2, reliability.temperature)
            branch_seconds = perf_counter() - start
        fixed = world.execute(q.history, q.probe_actions)
        probe_index = int("".join(map(str, q.probe_actions)), 2)
        if diagnostics:
            for measured in diagnostic_rows(fit, split.features.get(fit.name), q, modal, world,
                                            self.config["diagnostic_search_caps"]):
                self.diagnostics.append({"task_seed": split.seed, "scenario_id": q.id, "condition": q.condition,
                                         "method": fit.name, **measured})
        for horizon in self.config["horizons"]:
            for variant in variants:
                is_branch = variant in ("branch", "reliable")
                tree = branch if is_branch else modal
                generation_seconds = branch_seconds if is_branch else modal_seconds
                forecast = tree.path(maximum, probe_index)[:horizon]
                accuracy = mean(int(l.outcomes[i].argmax()) == y for (l, i), y in zip(forecast, fixed))
                row = self.base(split, q, horizon, fit, stage, variant, budget)
                row["probe_step_accuracy"] = accuracy
                row["calibration_fit_seconds"] = reliability.seconds if reliability else None
                start = perf_counter()
                options = reliability.options(variant) if reliability else (None, 0., 0.)
                choice = select(tree, q.goal, horizon, *options)
                scoring = perf_counter() - start
                terminal, fixed_index = forecast[-1]
                probe_goal_score = terminal.outcomes[fixed_index, q.goal]
                row["probe_goal_score"] = float(options[0](probe_goal_score, horizon)
                                                if options[0] is not None else probe_goal_score)
                row["probe_actual_goal"] = fixed[horizon-1] == q.goal
                start = perf_counter()
                actual = world.execute(q.history, choice.actions)
                execution = perf_counter() - start
                if fit.ood_threshold is not None:
                    row["ood_fraction"] = mean(bool(np.linalg.norm(l.latent[i]) > fit.ood_threshold)
                                               for l, i in tree.path(choice.length, choice.index))
                flag = choice.estimate >= .5 if reliability else choice.predicted[-1] == q.goal
                evaluations = sum(tree.state_evaluations[:horizon])
                self.record(row, choice.actions, actual, choice.predicted, choice.estimate, flag, choice.uncertainty,
                            1, 0, 2**(horizon+1)-2, evaluations, sum(tree.layer_seconds[:horizon]) + scoring, execution)
                self.rows[-1]["tree_build_seconds_h8"] = generation_seconds
                if diagnostics and horizon in (4, 8):
                    self.selected_diagnostics(split, q, fit, tree, horizon, choice, actual)
            if stage == STAGES[0]:
                row = self.base(split, q, horizon, fit, stage, "greedy", budget)
                row["probe_step_accuracy"] = accuracy
                start = perf_counter()
                plan = greedy_selection(fit, state, q.goal, horizon)
                seconds = perf_counter() - start
                start = perf_counter()
                actual = world.execute(q.history, plan.selected.actions)
                execution = perf_counter() - start
                predicted = tuple(x.symbol for x in plan.selected.predictions)
                self.record(row, plan.selected.actions, actual, predicted, plan.selected.score(q.goal),
                            predicted[-1] == q.goal, None, 1, 0, len(plan.candidates), len(plan.candidates),
                            seconds, execution)

    def selected_diagnostics(self, split, q, fit, tree, horizon, choice, actual):
        true, _ = true_states(fit, q.history, actual, split.features.get(fit.name))
        for i, ((level, index), action, observed) in enumerate(zip(tree.path(choice.length, choice.index),
                                                                  choice.actions, actual, strict=True)):
            teacher = fit.dynamics.scores(true[i:i+1], action)[0]
            prediction = int(level.outcomes[index].argmax())
            self.diagnostics.append({
                "kind": "selected_step", "task_seed": split.seed, "scenario_id": q.id, "condition": q.condition,
                "method": fit.name, "horizon": horizon, "step": i+1, "actual_symbol": observed,
                "teacher_symbol": int(teacher.argmax()), "teacher_correct": int(teacher.argmax()) == observed,
                "modal_symbol": prediction, "modal_correct": prediction == observed,
                "modal_top_score": float(level.outcomes[index].max()),
                "imagined_latent_ood": bool(np.linalg.norm(level.latent[index]) > fit.ood_threshold)
                if fit.ood_threshold is not None else None,
                "modal_latent_mse": float(np.mean((level.latent[index]-true[i+1])**2))
                if fit.ood_threshold is not None else None,
            })

    def baseline(self, split):
        self.fits(split)
        for name, fit in split.fits.items():
            self.baseline_digests[split.seed, name] = fitted_digest(fit)
        for name, engine in split.engines.items():
            self.native_digests[split.seed, name] = state_digest(protected(engine))
        for name, fit in split.fits.items():
            for q in split.scenarios:
                self.tick()
                self.run_tree(split, q, fit, STAGES[0], ("baseline",), diagnostics=True)
        for q in split.scenarios:
            for horizon in self.config["horizons"]:
                self.tick()
                start = perf_counter()
                plan = choose(world.Oracle().candidates(q.history, horizon), q.goal)
                elapsed = perf_counter() - start
                predicted = tuple(p.symbol for p in plan.selected.predictions)
                actual = world.execute(q.history, plan.selected.actions)
                row = self.base(split, q, horizon, None, STAGES[0], "oracle", 288)
                row["probe_step_accuracy"] = 1.
                self.record(row, plan.selected.actions, actual, predicted, plan.selected.score(q.goal),
                            predicted[-1] == q.goal, None, 1, 0, len(plan.candidates), len(plan.candidates), elapsed, None)
                rng = np.random.default_rng(key_for(f"random-{q.id}-{horizon}"))
                start = perf_counter()
                plan = random_plan(rng, horizon)
                elapsed = perf_counter() - start
                actual = world.execute(q.history, plan.selected.actions)
                self.record(self.base(split, q, horizon, None, STAGES[0], "random", 288),
                            plan.selected.actions, actual, (), None, None, None, 1, 0, 1, 0, elapsed, None)

    def memory(self, split):
        for name, encodings in split.features.items():
            for mode in WINDOWS:
                self.tick()
                fit = fit_intervention(name, mode, encodings, split.episodes[:self.config["training_episodes"]],
                                       self.config["comparison_width"], split.seeds["intervention_seed"], self.tick)
                digest = fitted_digest(fit)
                for q in split.scenarios:
                    self.tick()
                    self.run_tree(split, q, fit, STAGES[1], (mode,))
                if digest != fitted_digest(fit):
                    raise RuntimeError(f"Memory ablation changed fitted parameters for {name}/{mode}")

    def reliability(self, split):
        for name, fit in split.fits.items():
            self.tick()
            split.reliability[name] = calibrated_fit(fit, split.calibration, split.tune, world,
                                                       self.config, self.tick, split.features.get(name))
            self.calibrated_digests[split.seed, name] = state_digest(split.reliability[name])
            for q in split.scenarios:
                self.tick()
                self.run_tree(split, q, fit, STAGES[2], VARIANTS)
            self.calibration_metrics(split, name, fit)

    def calibration_metrics(self, split, name, fit):
        reliability = split.reliability[name]
        labels, predictions = [], []
        for q in split.scenarios:
            self.tick()
            actual = world.execute(q.history, q.probe_actions)
            states, _ = true_states(fit, q.history, actual, split.features.get(name))
            predictions.extend(fit.dynamics.scores(states[i:i+1], action)[0]
                               for i, action in enumerate(q.probe_actions))
            labels.extend(actual)
        y = np.asarray(labels)
        for mode, p in (("teacher_raw", np.asarray(predictions)),
                        ("teacher_temperature", probabilities(np.asarray(predictions), reliability.temperature))):
            conf = p.max(axis=-1)
            quality = binary_metrics(conf, p.argmax(-1) == y)
            self.calibration.append({
                "task_seed": split.seed, "method": name, "variant": mode, "horizon": 8, "n": len(y),
                "temperature": reliability.temperature, "calibration_rows": reliability.calibration_count,
                "evaluation_set": "heldout_teacher_forced", "brier": float(np.square(p - np.eye(4)[y]).sum(-1).mean()),
                "nll": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-9)).mean()), "ece": quality["ece"],
                "accuracy": float((p.argmax(-1) == y).mean()),
            })
        for variant in ("baseline", *VARIANTS):
            items = [r for r in self.rows if r["task_seed"] == split.seed and r["method"] == name and
                     r["variant"] == variant and r["stage"] in STAGES[:1]+STAGES[2:3]]
            for horizon in self.config["horizons"]:
                chosen = [r for r in items if r["horizon"] == horizon]
                scores = [r["prediction_score"] for r in chosen]
                truth = [r["actual_success"] for r in chosen]
                if not scores:
                    continue
                for dataset, p, y in (
                    ("heldout_selected_goals", scores, truth),
                    ("heldout_fixed_goals", [r["probe_goal_score"] for r in chosen],
                     [r["probe_actual_goal"] for r in chosen]),
                ):
                    self.calibration.append({
                        "task_seed": split.seed, "method": name, "variant": variant, "horizon": horizon,
                        "evaluation_set": dataset, "n": len(p),
                        "calibration_rows": reliability.calibration_count, "temperature": reliability.temperature,
                        "tuned_uncertainty": reliability.uncertainty, "tuned_reliability": reliability.reliability,
                        "tuning_success": reliability.tuning_success, "calibration_seconds": reliability.seconds,
                        **binary_metrics(p, y),
                    })

    def adaptive(self, split):
        open_rows = {(r["scenario_id"], r["horizon"], r["method"]): r for r in self.rows
                     if r["stage"] == STAGES[2] and r["task_seed"] == split.seed and r["variant"] == "reliable"}
        for name, fit in split.fits.items():
            engine = split.engines.get(name)
            prior = state_digest(protected(engine)) if engine else None
            reliability = split.reliability[name]
            for q in split.scenarios:
                for horizon in self.config["horizons"]:
                    self.tick()
                    row = self.base(split, q, horizon, fit, STAGES[3], "receding", 288)
                    live = Live(engine, fit, q.history) if engine else None
                    receding = recede(fit, reliability, q.history, q.goal, horizon, world.transition, live)
                    old = open_rows[q.id, horizon, name]
                    row["open_loop_success"] = old["actual_success"]
                    row["open_loop_prefix_hit"] = q.goal in old["actual_symbols"]
                    row["recovered_beyond_open_loop_prefix"] = (
                        receding["actual"][-1] == q.goal
                        if not row["open_loop_prefix_hit"] and row["reachable"] else None)
                    row["open_loop_step_error"] = old["step_accuracy"] < 1
                    row["recovered_open_failure"] = (receding["actual"][-1] == q.goal
                                                      if not old["actual_success"] and row["reachable"] else None)
                    row["recovered_after_own_prediction_error"] = (
                        receding["actual"][-1] == q.goal
                        if receding["actual"] != receding["predicted"] and row["reachable"] else None)
                    row["first_action_prediction_correct"] = receding["actual"][0] == receding["predicted"][0]
                    row["calibration_fit_seconds"] = reliability.seconds
                    self.record(row, receding["actions"], receding["actual"], receding["predicted"], None,
                                receding["predicted"][-1] == q.goal, None, receding["planning_calls"],
                                len(receding["actual"]), receding["candidate_count"], receding["state_evaluations"],
                                receding["search_seconds"], receding["execution_seconds"])
            if engine and state_digest(protected(engine)) != prior:
                raise RuntimeError(f"Adaptive execution modified protected weights for {name}")

    def sample_efficiency(self, split):
        episode_width = self.config["training_symbols_per_episode"] - 3
        inherited = [r for r in self.rows if r["stage"] == STAGES[0] and r["task_seed"] == split.seed
                     and r["variant"] == "baseline"]
        self.rows.extend({**row, "stage": STAGES[4]} for row in inherited)
        for budget in self.config["experience_budgets"]:
            if budget == 288:
                continue
            for name in METHODS:
                self.tick()
                episodes = split.episodes[:budget // episode_width]
                if name in ARCHITECTURES:
                    data = split.training[name]
                    if budget > len(data.actions):
                        start = perf_counter()
                        extended = feature_rows(episodes[len(data.actions)//episode_width:],
                                                split.features[name].stream, self.tick)
                        data = FeatureRows(*(np.concatenate((a, b)) for a, b in
                                             zip(vars(data).values(), vars(extended).values(), strict=True)))
                        split.timings[name, budget] = split.timings[name, 288] + perf_counter()-start
                    fit = fit_native(name, data.prefix(budget), split.features[name])
                else:
                    fit = fit_control(name, episodes, self.config["comparison_width"], self.tick)
                digest = fitted_digest(fit)
                for q in split.scenarios:
                    self.tick()
                    self.run_tree(split, q, fit, STAGES[4], ("baseline",), budget)
                if digest != fitted_digest(fit):
                    raise RuntimeError(f"Sample efficiency evaluation modified {name}")

    def trace_tree(self, tree, goal, horizon, picked, parameters):
        from dataclasses import asdict

        calibration, penalty, cost = parameters
        candidates = []
        for depth, level in enumerate(tree.levels[:horizon], 1):
            estimates = level.outcomes[:, goal]
            if calibration is not None:
                estimates = calibration(estimates, depth)
            for idx, estimate in enumerate(estimates):
                objective = float(estimate - penalty*level.uncertainty[idx] - cost*depth)
                candidates.append({
                    "actions": actions_for(depth, idx), "terminal_mixture": level.outcomes[idx].tolist(),
                    "terminal_goal_score": float(level.outcomes[idx, goal]), "calibrated_goal_score":
                    float(estimate) if calibration is not None else None,
                    "uncertainty": float(level.uncertainty[idx]), "retained_mass": float(level.retained[idx]),
                    "objective": objective, "selected": (depth, idx) == (picked.length, picked.index),
                })
        for candidate in candidates:
            acts = candidate["actions"]
            index = int("".join(map(str, acts)), 2)
            candidate["trajectory"] = [{"scores": l.outcomes[i].tolist(), "symbol": int(l.outcomes[i].argmax()),
                                         "retained_mass": float(l.retained[i])}
                                        for l, i in tree.path(len(acts), index)]
        return {
            "criterion": "highest_objective_then_shortest_then_lexicographic",
            "penalty": penalty, "action_cost": cost, "selection": {**asdict(picked), "actions": picked.actions},
            "native_activity": capture.measurement(reason="This trajectory advances the fitted model state."),
            "state_evaluations": sum(tree.state_evaluations[:horizon]), "candidates": candidates,
        }

    def export_traces(self):
        index = {(r["task_seed"], r["scenario_id"], r["horizon"], r["method"], r["variant"]): r for r in self.rows
                 if r["stage"] in (STAGES[0], STAGES[2], STAGES[3])}
        chosen = []
        covered = set()
        possibilities = [(split, q, h) for split in self.splits for q in split.scenarios for h in (2, 4)
                         if h in self.config["horizons"] and split.truth[q.id, h][0]]
        def labels(item):
            split, q, horizon = item
            return {(name, variant, index[split.seed, q.id, horizon, name, variant]["actual_success"])
                    for name in ARCHITECTURES for variant in ("baseline", "reliable", "receding")}
        needed = set().union(*(labels(item) for item in possibilities))
        while covered < needed:
            case = max(possibilities, key=lambda item: (len(labels(item) - covered), -item[2]))
            covered |= labels(case)
            chosen.append(case)
        if possibilities and not any(horizon == 4 for _, _, horizon in chosen):
            longer = [item for item in possibilities if item[2] == 4 and item[1].condition == "switch"]
            if longer:
                chosen.append(max(longer, key=lambda item: len(labels(item))))
        for split, q, horizon in chosen:
            self.tick()
            traces = []
            for name, fit in split.fits.items():
                reliability = split.reliability[name]
                engine = split.engines.get(name)
                if engine:
                    engine.model, engine.recall_head = fit.dynamics.model, fit.recall_head
                for variant in ("baseline", "reliable", "receding"):
                    expected = index[split.seed, q.id, horizon, name, variant]
                    live = Live(engine, fit, q.history, recording=True) if engine else None
                    initial = (live.state() if live else fit.initial(q.history))
                    if not np.array_equal(initial, fit.initial(q.history)):
                        raise RuntimeError("Trace replay changed initial LOGOS state")
                    options = reliability.options(variant)
                    if variant == "receding":
                        result = recede(fit, reliability, q.history, q.goal, horizon, world.transition, live, trace=True)
                        actions, actual, predicted = (result[k] for k in ("actions", "actual", "predicted"))
                        plans = [{"step": i+1, "executed_action": picked.actions[0], "real_observation": observed,
                                  "prediction_error": picked.predicted[0] != observed,
                                  **self.trace_tree(tree, q.goal, horizon-i, picked, options)}
                                 for i, (tree, picked, observed) in enumerate(result["replans"])]
                    else:
                        branch = variant == "reliable"
                        tree = imagine(fit.dynamics, initial, horizon, 2 if branch else 1,
                                       reliability.temperature if branch else None)
                        picked = select(tree, q.goal, horizon, *options)
                        actions, predicted = picked.actions, picked.predicted
                        actual = world.execute(q.history, actions)
                        for obs in actual:
                            if live:
                                live.observe(obs)
                        plans = [self.trace_tree(tree, q.goal, horizon, picked, options)]
                    if (actions, actual, predicted) != tuple(expected[k] for k in
                                                            ("actions", "actual_symbols", "predicted_symbols")):
                        raise RuntimeError("Trace diverged from query replay")
                    traces.append({
                        "method": name, "variant": variant, "checkpoint_fingerprint": expected["checkpoint_sha256"],
                        "initial_observations": capture.measurement(live.events[:3]) if live else
                        capture.measurement(reason="Conventional control has no native neural activity."),
                        "planning_calls": plans,
                        "execution": {"actions": actions, "observations": actual, "predicted": predicted,
                                      "prediction_error_per_step": [p != y for p, y in zip(predicted, actual, strict=True)],
                                      "native_states": capture.measurement(live.events[3:]) if live else
                                      capture.measurement(reason="Conventional control has no native neural activity.")},
                        "outcome": {k: expected[k] for k in ("actual_success", "reachable", "prediction_disagreement",
                                                           "modal_disagreement", "recovered_open_failure")},
                        "cost": {k: expected[k] for k in ("search_seconds", "execution_seconds", "observations",
                                                        "candidate_count", "state_evaluations")},
                    })
            filename = f"demos/{q.id}-h{horizon}.json"
            self.json_file(filename, {"schema": SCHEMA, "experiment": self.config["experiment"], "scenario": q.id,
                                      "scenario_group": q.group, "task_seed": split.seed, "condition": q.condition,
                                      "history": q.history, "goal": q.goal, "actions": [0, 1], "horizon": horizon,
                                      "runs": traces}, compact=True)
            self.trace_files.append(filename)

    def finish(self, status, error):
        summary = list(summaries(self.rows))
        later = file_hashes(self.config)
        intact = self.fingerprints == later and all(
            later.get(name) == entry["sha256"] for name, entry in self.config["trusted_checkpoints"].items())
        intact = intact and all(row["unchanged"] for row in self.integrity)
        self.csv_file("queries.csv", self.rows, ["stage", "task_seed", "method", "variant", "horizon", "scenario_id"])
        self.csv_file("summary.csv", summary, ["stage", "method", "variant", "horizon", "condition"])
        self.csv_file("ablations.csv", [r for r in summary if r["stage"] == STAGES[1]], ["stage", "method", "variant"])
        curves = [r for r in summary if r["stage"] == STAGES[4]]
        self.csv_file("learning_curves.csv", curves, ["stage", "method", "budget", "horizon"])
        self.csv_file("diagnostics.csv", self.diagnostics, ["kind", "method", "scenario_id", "step"])
        self.csv_file("calibration.csv", self.calibration, ["method", "variant", "evaluation_set"])
        self.csv_file("paired_comparisons.csv", list(paired(self.rows)), ["stage", "method", "variant", "scenario_id"])
        self.csv_file("integrity.csv", self.integrity, ["task_seed", "method", "unchanged"])
        current = {(r["stage"], r["method"], r["variant"], r["horizon"], r["condition"]): r
                   for r in summary if r["stage"] != STAGES[4]}
        milestones = {}
        for name in METHODS:
            milestones[name] = {}
            for stage, variant in ((STAGES[0], "baseline"), (STAGES[2], "reliable"), (STAGES[3], "receding")):
                specs = ((8, "all"), (4, "all"), (2, "temporal"), (2, "switch"))
                records = [current.get((stage, name, variant, horizon, cond), {}) for horizon, cond in specs]
                h8, h4, temporal, switch = records
                rate8, rate4 = h8.get("reachable_goal_rate"), h4.get("reachable_goal_rate")
                values = {
                    "h8_reachable": rate8, "h8_disagreement": h8.get("prediction_disagreement"),
                    "h2_temporal_pairs": temporal.get("pair_success_rate"), "h2_switch_pairs": switch.get("pair_success_rate"),
                    "h4_to_h8_degradation": rate4-rate8 if rate4 is not None and rate8 is not None else None,
                }
                milestone_cutoffs = {"h8_reachable": (.85, "min"), "h8_disagreement": (.15, "max"),
                                     "h2_temporal_pairs": (.8, "min"), "h2_switch_pairs": (.9, "min"),
                                     "h4_to_h8_degradation": (.05, "max")}
                milestones[name][variant] = {
                    key: {"value": val, "threshold": milestone_cutoffs[key][0],
                          "met": None if val is None else (val >= milestone_cutoffs[key][0]
                                  if milestone_cutoffs[key][1] == "min" else val <= milestone_cutoffs[key][0])}
                    for key, val in values.items()
                }
        if not intact and status == "completed":
            status, error = "error", "Checkpoint or fitted integrity check failed"
        self.json_file("decision.json", {
            "experiment": self.config["experiment"], "status": status, "error": error,
            "complete": status == "completed", "elapsed_seconds": perf_counter()-self.started,
            "budget_seconds": self.config["budget_seconds"], "completed_blocks": self.completed,
            "incomplete_blocks": [b for b in self.blocks if b not in self.completed],
            "queries": len(self.rows), "diagnostics": len(self.diagnostics), "traces": self.trace_files,
            "prior_rates": self.earlier, "milestones": milestones,
            "checkpoint_fingerprints_before": self.fingerprints, "checkpoint_fingerprints_after": later,
            "checkpoint_and_fitted_integrity": intact, "neural_individuals_per_candidate": 1,
            "python": platform.python_version(), "numpy": np.__version__,
        })

    def run(self):
        status, error = "completed", None
        try:
            self.earlier = verify_previous()
            self.fingerprints = file_hashes(self.config)
            self.json_file("config.json", self.config)
            self.tick()
            self.splits = [prepare_split(split, self.config) for split in self.config["task_splits"]]
            functions = (self.baseline, self.memory, self.reliability, self.adaptive, self.sample_efficiency)
            for stage, function in zip(STAGES, functions, strict=True):
                for split in self.splits:
                    self.tick()
                    function(split)
                    self.completed.append((stage, split.seed))
                    print(f"{stage} split {split.seed} completed at {perf_counter()-self.started:.2f}s", flush=True)
                if stage == STAGES[3]:
                    self.export_traces()
        except Deadline:
            status = "budget_exceeded"
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            for split in self.splits:
                for name, fit in split.fits.items():
                    engine = split.engines.get(name)
                    before = self.baseline_digests.get((split.seed, name))
                    after = fitted_digest(fit)
                    parent = state_digest(engine.parent) if engine else None
                    native_before = self.native_digests.get((split.seed, name))
                    native_after = state_digest(protected(engine)) if engine else None
                    calibrated_before = self.calibrated_digests.get((split.seed, name))
                    calibrated_after = state_digest(split.reliability[name]) if name in split.reliability else None
                    self.integrity.append({
                        "task_seed": split.seed, "method": name, "fitted_before": before, "fitted_after": after,
                        "protected_before": native_before, "protected_after": native_after,
                        "parent_before": engine.parent_digest if engine else None, "parent_after": parent,
                        "calibrator_before": calibrated_before, "calibrator_after": calibrated_after,
                        "unchanged": ((before is None or before == after) and
                                      (calibrated_before is None or calibrated_before == calibrated_after) and
                                      (not engine or (engine.parent_digest == parent and
                                                      (native_before is None or native_before == native_after)))),
                    })
            self.finish(status, error)


def fitted_digest(fit):
    return state_digest((fit.dynamics.model, fit.native_heads, fit.recall_head))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=float)
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text())
    if args.budget_seconds is not None:
        if not np.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
            parser.error("budget must be positive and finite")
        config["budget_seconds"] = args.budget_seconds
    stamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d-%H%M%S-%f")
    path = HERE / "results" / stamp
    path.mkdir(exist_ok=False)
    print(f"Writing {path.relative_to(ROOT)}", flush=True)
    Pilot(config, path).run()


if __name__ == "__main__":
    main()
