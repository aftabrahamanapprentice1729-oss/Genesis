#!/usr/bin/env python3
"""COGNITION-0002 — The Thought Experiment, bounded checkpoint-backed pilot."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
import platform
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.cognition.logos import Logos, PATHS, sha, state_digest
from src.cognition.planning import (
    ACTIONS, CountTransitions, choose, enumerate_trajectories, greedy, logos_step,
    random_plan, rollout,
)

from metrics import comparisons, outcome, pair_groups, summary
from telemetry import SCHEMA, trace_result
from world import Oracle, SYMBOLS, answers, execute, fixtures, training_episodes

ARCHITECTURES = {"TRINITY-S": "TRINITY", "AEON": "AEON", "AEON-S2-K1": "AEON-S2-K1"}
LEARNED = (*ARCHITECTURES, "history", "current")
METHODS = ("random", "oracle", *LEARNED, *(f"{name}-greedy" for name in LEARNED))
BASELINES = {
    name: (f"{name}-greedy", "random", "history", "current", "oracle") for name in ARCHITECTURES
}
BASELINES.update(history=("history-greedy", "current", "random", "oracle"),
                 current=("current-greedy", "random", "oracle"))


class BudgetExpired(Exception):
    pass


class Pilot:
    def __init__(self, config, output, budget_seconds):
        self.config = config
        self.output = output
        self.budget = budget_seconds
        self.start = perf_counter()
        self.rows = []
        self.models = {}
        self.demos = {}
        self.fit_log = []
        self.written_traces = []
        self.completed_blocks = []
        self.expected = 0
        self.checkpoint_hashes = {}

    def check_time(self):
        if perf_counter() - self.start >= self.budget:
            raise BudgetExpired

    def write(self, name, value):
        self.check_time()
        self.json_file(name, value)

    def json_file(self, name, value):
        path = self.output / name
        path.parent.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def csv_file(self, name, rows, fallback_fields):
        path = self.output / name
        with path.with_suffix(".tmp").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else fallback_fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, separators=(",", ":"))
                                 if isinstance(value, (list, tuple, dict)) else value
                                 for key, value in row.items()})
        path.with_suffix(".tmp").replace(path)

    def verify(self):
        integrity = {}
        for name, info in self.config["trusted_checkpoints"].items():
            after = sha(ROOT / PATHS[name])
            before = self.checkpoint_hashes.get(name)
            expected = info["sha256"]
            integrity[name] = {"expected": expected, "before": before, "after": after,
                               "unchanged": before == after == expected}
        return integrity

    def prepare(self):
        for name, info in self.config["trusted_checkpoints"].items():
            actual = sha(ROOT / PATHS[name])
            self.checkpoint_hashes[name] = actual
            if actual != info["sha256"]:
                raise ValueError(f"Checkpoint fingerprint mismatch for {name}; refusing to deserialize")
        self.expected = (len(self.config["task_splits"]) * (3 * self.config["basic_scenarios_per_stratum"] +
                         4 * self.config["paired_groups_per_condition"]) *
                         len(self.config["horizons"]) * len(METHODS))
        self.json_file("config.json", {**self.config, "budget_seconds": self.budget})

    def fit(self, method, split, episodes):
        start = perf_counter()
        name = ARCHITECTURES.get(method)
        engine = None
        if name is not None:
            engine = Logos.from_checkpoint(name, self.config["sensory_permutation_seed"])
            engine.fit(episodes)
            fitted = engine.model, engine.recall_head, *engine.native_heads
            arrays = tuple(value for obj in (engine.model, *engine.model.head, *fitted[1:])
                           for value in vars(obj).values() if isinstance(value, np.ndarray))
            for value in arrays:
                value.flags.writeable = False
            latent_dim = engine.model.mu.size
            native_dim = engine.recall_head.mu.size
            weights = engine.model.W.size + sum(head.W.size for head in engine.model.head)
            recall_weights = engine.recall_head.W.size
            unused_native_prediction = sum(head.W.size for head in engine.native_heads)
            captured_native = state_digest(protected(engine))
        else:
            engine_model = CountTransitions(episodes, method == "history")
            fitted = (engine_model,)
            arrays = (engine_model.current_counts,) if method == "current" else (
                engine_model.current_counts, engine_model.history_counts)
            latent_dim = native_dim = None
            weights, recall_weights, unused_native_prediction = sum(array.size for array in arrays), 0, 0
            captured_native = None
        digest = state_digest(fitted)
        self.fit_log.append({
            **split, "method": method, "training_episodes": len(episodes),
            "fit_transitions": sum(len(item["actions"]) - 2 for item in episodes),
            "observations_presented": sum(len(item["symbols"]) for item in episodes),
            "distinct_history_actions": len({
                (*item["symbols"][i-2:i+1], item["actions"][i]) for item in episodes
                for i in range(2, len(item["actions"]))
            }),
            "fit_seconds": perf_counter() - start,
            "latent_dimension": latent_dim, "native_dimension": native_dim,
            "planning_coefficients_or_count_cells": weights, "recall_coefficients": recall_weights,
            "unused_native_prediction_coefficients": unused_native_prediction,
            "normalization_scalars": sum(a.size for a in arrays) - weights - recall_weights - unused_native_prediction,
            "fitted_digest": digest, "fitted_after": None,
            "protected_weights_before": captured_native, "protected_weights_after": None,
            "parent_state_before": engine.parent_digest if engine else None, "parent_state_after": None,
        })
        self.models[split["scenario_seed"], method] = engine
        return engine, fitted, self.fit_log[-1]

    def record(self, method, split, scenario, horizon, search, seconds,
               probe, initial_digest, recalled, recall_source, fitted_digest, truth):
        start = scenario.history
        actual = execute(start, search.selected.actions)
        actual_probe = execute(start, scenario.probe_actions[:horizon])
        name = method.removesuffix("-greedy")
        checkpoint = self.config["trusted_checkpoints"].get(ARCHITECTURES.get(name), {})
        row = {
            "method": method, "architecture": name if checkpoint else None,
            "checkpoint_sha256": checkpoint.get("sha256"), "brain_seed": checkpoint.get("brain_seed"),
            "task_seed": split["scenario_seed"], "training_seed": split["training_seed"],
            "scenario_id": scenario.id, "scenario_group": scenario.group, "condition": scenario.condition,
            "horizon": horizon, "history": start, "goal": scenario.goal,
            "recalled_lag2": recalled, "recall_source": recall_source,
            "recall_accuracy": recalled == start[-3] if recalled is not None else None,
            **truth, "actions": search.selected.actions, "actual_symbols": actual,
            "probe_actions": scenario.probe_actions[:horizon], "probe_actual_symbols": actual_probe,
            "selection_criterion": search.criterion, "candidate_count": len(search.candidates),
            "plan_length": len(search.selected.actions), "search_seconds": seconds,
            "initial_stream_digest": initial_digest, "fitted_digest": fitted_digest,
            **outcome(scenario.goal, search.selected, actual, probe, actual_probe),
        }
        if row["actual_success"] and not row["reachable"]:
            raise AssertionError("Reachability disagrees with execution")
        self.rows.append(row)
        if horizon in (2, 4):
            self.demos.setdefault((scenario.id, horizon), {})[method] = row, search, probe, scenario

    def run_controls(self, split, scenarios):
        oracle = Oracle()
        truth = {}
        for scenario in scenarios:
            self.check_time()
            for horizon in self.config["horizons"]:
                start = perf_counter()
                candidates = oracle.candidates(scenario.history, horizon)
                search = choose(candidates, scenario.goal)
                seconds = perf_counter() - start
                plans = answers(candidates, scenario.goal, horizon)
                reachability = {"reachable": bool(plans), "shortest_length": len(plans[0]) if plans else None,
                                "valid_first_actions": sorted({plan[0] for plan in plans})}
                truth[scenario.id, horizon] = reachability
                probe = rollout(oracle.step, scenario.history, scenario.probe_actions[:horizon])
                self.record("oracle", split, scenario, horizon, search, seconds, probe,
                            None, None, "unavailable", None, reachability)
                key = f"{scenario.id}-{horizon}".encode()
                rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], "big"))
                start = perf_counter()
                search = random_plan(rng, horizon)
                self.record("random", split, scenario, horizon, search, perf_counter() - start,
                            None, None, None, "unavailable", None, reachability)
        self.completed_blocks.append([split["scenario_seed"], "controls"])
        return truth

    def run_learned(self, method, split, scenarios, episodes, truth):
        self.check_time()
        engine, fitted, audit = self.fit(method, split, episodes)
        digest = audit["fitted_digest"]
        if engine:
            step = logos_step(engine.model)
        else:
            model = fitted[0]
            step = model.step
        grouped = {}
        for scenario in scenarios:
            grouped.setdefault(scenario.history, []).append(scenario)
        try:
            for history, group in grouped.items():
                self.check_time()
                if engine:
                    engine.reset()
                    for symbol in history:
                        engine.observe(symbol)
                    state = engine.model.encode(engine.stream.p)
                    stream_digest = state_digest(engine.stream.b)
                    recalled = int(np.argmax(engine.recall()))
                    source = "native_lag2_ridge"
                else:
                    state = model.initial(history)
                    stream_digest = None
                    recalled = state[0] if model.history else None
                    source = "explicit_lag2" if model.history else "unavailable"
                # Both goals in a switch query use the very same prepared state and fitted model.
                for horizon in self.config["horizons"]:
                    start = perf_counter()
                    candidates = tuple(enumerate_trajectories(step, state, horizon))
                    rollout_seconds = perf_counter() - start
                    for scenario in group:
                        probe = rollout(step, state, scenario.probe_actions[:horizon])
                        reachability = truth[scenario.id, horizon]
                        start = perf_counter()
                        search = choose(candidates, scenario.goal)
                        elapsed = rollout_seconds + perf_counter() - start
                        self.record(method, split, scenario, horizon, search, elapsed, probe,
                                    stream_digest, recalled, source, digest, reachability)
                        start = perf_counter()
                        search = greedy(step, state, scenario.goal, horizon)
                        elapsed = perf_counter() - start
                        self.record(f"{method}-greedy", split, scenario, horizon, search, elapsed, probe,
                                    stream_digest, recalled, source, digest, reachability)
                if engine and state_digest(engine.stream.b) != stream_digest:
                    raise RuntimeError("Planning mutated live neural state during goal queries")
        finally:
            audit["fitted_after"] = state_digest(fitted)
            if engine:
                audit["parent_state_after"] = state_digest(engine.parent)
                audit["protected_weights_after"] = state_digest(protected(engine))
            if any(audit[f"{key}_after"] != audit[f"{key}_before"]
                   for key in ("parent_state", "protected_weights")) or audit["fitted_after"] != digest:
                raise RuntimeError(f"Frozen weights changed for {method}")
        self.completed_blocks.append([split["scenario_seed"], method])

    def export_demos(self):
        # Prefer small exhaustive trees. Greedily cover actual successes and
        # reachable failures across methods and keep the same query for all.
        pool = {key: packet for key, packet in self.demos.items() if set(packet) == set(METHODS)}
        def labels(packet):
            sample = packet["oracle"][0]
            observed = {(method, run[0]["actual_success"]) for method, run in packet.items()
                        if run[0]["reachable"]}
            observed.add(("condition", sample["condition"]))
            if not sample["reachable"] and sample["condition"] == "basic" and sample["horizon"] == 4:
                observed.add(("case", "unreachable"))
            return observed

        # Use oracle reachability at eight actions to distinguish a globally
        # bounded-out fixture from a three-action goal at a shorter horizon.
        unreachable = {row["scenario_id"] for row in self.rows if row["method"] == "oracle"
                       and row["horizon"] == 8 and not row["reachable"]}
        pool = {key: packet for key, packet in pool.items()
                if packet["oracle"][0]["reachable"] or key[0] in unreachable}
        coverage = set().union(*(labels(packet) for packet in pool.values()))
        selected = set()
        while coverage:
            key = min(pool, key=lambda item: (-len(labels(pool[item]) & coverage), item[1], item[0]))
            packet = pool[key]
            coverage -= labels(packet)
            selected.add(key)
            scenario = packet["oracle"][3]
            if scenario.condition in ("temporal", "switch"):
                selected.update(other for other, companion in pool.items() if other[1] == key[1]
                                and companion["oracle"][3].group == scenario.group)

        for key in sorted(selected):
            packet = pool[key]
            self.check_time()
            entries = []
            for method in METHODS:
                row, search, probe, scenario = packet[method]
                engine = self.models.get((row["task_seed"], method.removesuffix("-greedy")))
                entries.append(trace_result(row, search, probe, engine, scenario))
            filename = f"demos/{scenario.id}-h{key[1]}.json"
            self.write(filename, {"schema": SCHEMA, "experiment": "COGNITION-0002",
                                  "task_seed": row["task_seed"], "horizon": key[1],
                                  "scenario": asdict(scenario), "available_actions": ACTIONS,
                                  "symbols": SYMBOLS, "runs": entries})
            self.written_traces.append(filename)

    def finish(self, status, error=None):
        integrity = self.verify()
        if status == "completed" and not all(item["unchanged"] for item in integrity.values()):
            status, error = "error", "Checkpoint integrity check failed"
        expected_blocks = [(split["scenario_seed"], name) for split in self.config["task_splits"]
                           for name in ("controls", *LEARNED)]
        completed = {tuple(block) for block in self.completed_blocks}
        self.csv_file("queries.csv", self.rows, ["method", "scenario_id", "horizon"])
        self.csv_file("summary.csv", summary(self.rows), ["method", "condition", "horizon"])
        self.csv_file("paired_comparisons.csv", comparisons(self.rows, BASELINES),
                      ["method", "baseline", "scenario_id", "horizon"])
        self.csv_file("scenario_pairs.csv", pair_groups(self.rows), ["method", "group", "horizon"])
        self.csv_file("fits.csv", self.fit_log, ["method", "training_seed", "scenario_seed"])
        self.json_file("decision.json", {
            "experiment": "COGNITION-0002", "status": status, "error": error,
            "complete": status == "completed",
            "wall_seconds": perf_counter() - self.start, "budget_seconds": self.budget,
            "completed_queries": len(self.rows), "expected_queries": self.expected,
            "completed_blocks": self.completed_blocks,
            "incomplete_blocks": [block for block in expected_blocks if block not in completed],
            "checkpoints": integrity,
            "traces": self.written_traces,
            "python": platform.python_version(), "numpy": np.__version__,
        })
        if status == "error" and error == "Checkpoint integrity check failed":
            raise RuntimeError(error)

    def run(self):
        status, error = "completed", None
        try:
            self.prepare()
            for split in self.config["task_splits"]:
                seed = split["scenario_seed"]
                scenarios = fixtures(seed, self.config["paired_groups_per_condition"],
                                     self.config["basic_scenarios_per_stratum"])
                episodes = training_episodes(split["training_seed"], self.config["training_episodes"],
                                             self.config["training_symbols_per_episode"])
                truth = self.run_controls(split, scenarios)
                for method in LEARNED:
                    self.run_learned(method, split, scenarios, episodes, truth)
                    print(f"Completed {seed} {method} at {perf_counter() - self.start:.2f}s", flush=True)
            if len(self.rows) != self.expected:
                raise RuntimeError("The completed query count differs from the configured design")
            self.export_demos()
            self.check_time()
        except BudgetExpired:
            status = "budget_exceeded"
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.finish(status, error)


def protected(engine):
    b = engine.stream.b
    if engine.name == "TRINITY":
        return b.W, b.encoder, b.memory, b.pca_c, b.pca_e, b.fusion, b.learner
    return b.plastic_state(), b.encoder, b.feature_map, b.code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=float)
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text())
    seconds = config["budget_seconds"] if args.budget_seconds is None else args.budget_seconds
    if not np.isfinite(seconds) or seconds <= 0:
        parser.error("--budget-seconds must be positive and finite")
    timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d-%H%M%S-%f")
    output = HERE / "results" / timestamp
    output.mkdir(exist_ok=False)
    print(f"Writing {output.relative_to(ROOT)}", flush=True)
    Pilot(config, output, seconds).run()


if __name__ == "__main__":
    main()
