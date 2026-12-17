#!/usr/bin/env python3
"""NOESIS — staged compositional cognition benchmark."""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import resource
from statistics import mean
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.cognition.composition import (
    TransitionModel, condition, fit_reliability, fixed_rollout,
    greedy, imagine, initial_belief, select,
)
from src.cognition.logos import PATHS, sha, state_digest
from src.cognition.planning import random_plan

from noesis_world import (
    OBJECT, OBJECTS, Episode, Workbench, event, experiences, fixtures, oracle_plan, perturb, prompt, validation_examples,
)
from sensors import (
    ARCHITECTURES, CONTROLS, DIAGNOSTIC_VARIANTS, NATIVE_VARIANTS, Decoder, NativeEncoder, Reservoir,
    association_scope, load_engine, protected,
)

METHODS = (*ARCHITECTURES, *CONTROLS, "random", "oracle")
TRAINED = (*ARCHITECTURES, *CONTROLS)
STAGES = ("environment", "memory", "composition", "thinking_robustness", "dream")
SENSING = ("clean", "missing", "corrupted", "irrelevant")
OFFLINE = ("no_offline", "real_replay", "generated", "additional_real", "shuffled_replay")
SCHEMA = "genesis.cognition.noesis/1"


class Deadline(Exception):
    pass


def seed_for(*items):
    return int.from_bytes(sha256(repr(items).encode()).digest()[:8], "big")


def average(values):
    items = [item for item in values if item is not None]
    return mean(items) if items else None


def accuracy(predicted, actual):
    return average([p == y for p, y in zip(predicted, actual, strict=True)]) if predicted else None


@dataclass
class Split:
    settings: dict
    world: Workbench
    episodes: list
    tests: list
    dream_tests: list
    rows: list
    models: dict
    calibration: dict
    dream_models: dict
    offline_data: dict
    model_seconds: dict

    @property
    def seed(self):
        return self.settings["world_seed"]


def prepare(settings, amount):
    world = Workbench(settings["world_seed"])
    episodes = experiences(world, settings["training_seed"])
    test = fixtures(world, settings["fixture_seed"], "test", amount)
    dream = fixtures(world, settings["dream_seed"], "dream", amount)
    rows = [sample for episode in episodes for sample in episode.rows()]
    lowest = {(ep.mode, ep.source, ep.actions) for ep in episodes}
    if any((q.mode, q.source, solution) in lowest for q in (*test, *dream) for solution in q.solutions):
        raise ValueError("A complete evaluation solution appeared in the training episodes")
    return Split(settings, world, episodes, test, dream, rows, {}, {}, {}, {}, {})


def calibrate(split, name, decoder, model, config, tick):
    data = []
    for mode, source, delay, actions in validation_examples(split.world, split.settings["validation_seed"],
                                                            config["validation_plans"]):
        tick()
        probabilities = decoder.decode(prompt(mode, source, delay, "validation"), current_only=name == "current")
        terminal = fixed_rollout(model, initial_belief(*probabilities), actions).distributions[-1]
        actual = split.world.run(mode, source, actions)[-1]
        data.extend((float(score), len(actions), goal == actual) for goal, score in enumerate(terminal))
    return fit_reliability(data)


def adaptive(model, initial, decoder, goal, budget, observe_environment, trace=False):
    """Choose one action per call. Only committed actions reach the observer."""
    belief = initial
    plans, actions, predicted, actual = [], [], [], []
    search_seconds = feedback_seconds = 0.
    considered = 0
    while len(actions) < budget:
        remaining = budget - len(actions)
        start = perf_counter()
        candidates = imagine(model, belief, remaining)
        choice = select(candidates, goal)
        after = model.advance(belief, choice.actions[0])
        search_seconds += perf_counter() - start
        action = choice.actions[0]
        start = perf_counter()
        observation = observe_environment(action)
        evidence = decoder.object_scores(observation)
        belief = condition(after, evidence)
        feedback_seconds += perf_counter() - start
        observed = observation[1]*4 + observation[2]
        predicted.append(choice.symbols[0])
        actual.append(observed)
        actions.append(action)
        considered += len(candidates)
        if trace:
            plans.append((choice, candidates, observed))
        if int(evidence.argmax()) == goal:
            break
    return tuple(actions), tuple(predicted), tuple(actual), plans, considered, search_seconds, feedback_seconds


def brain_telemetry():
    legacy = HERE.parent / "COGNITION-0002" / "telemetry.py"
    spec = importlib.util.spec_from_file_location("noesis_native_capture", legacy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CaptureSession:
    """Use the established native telemetry hooks without a LOGOS lag-2 probe."""

    def __init__(self, encoder):
        self.name = encoder.engine.name
        self.stream = encoder.fresh()

    def observe(self, symbol):
        self.stream.observe(symbol)
        return {"neural": self.stream.telemetry}

    def recall(self):
        return None


def capture_events(encoder, tokens, association=True):
    capture = brain_telemetry()
    session = CaptureSession(encoder)
    result = []
    with association_scope(session.stream, association):
        for observed in tokens:
            samples = capture.observe(session, observed)
            for sample in samples:
                del sample["recall_lag2_scores"]
            result.append({"event_tokens": observed, "native_digit_endpoints": samples})
    return result


class Pilot:
    def __init__(self, config, output):
        self.config, self.output = config, output
        self.start = perf_counter()
        self.deadline = self.start + max(0, config["budget_seconds"] - 3)
        self.records, self.inference, self.completed, self.traces = [], [], [], []
        self.engines, self.encoders, self.decoders, self.decoder_seconds = {}, {}, {}, {}
        self.decoder_baselines, self.model_baselines, self.core_baselines = {}, {}, {}
        self.splits, self.offline_log = [], []
        self.before = {}
        self.integrity = []
        self.trace_index = {}

    def tick(self):
        if perf_counter() >= self.deadline:
            raise Deadline

    def json_file(self, file, value, compact=False):
        path = self.output / file
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, allow_nan=False, indent=None if compact else 2) + "\n")
        temp.replace(path)

    def csv_file(self, file, rows, standard):
        fields = list(dict.fromkeys([*standard, *(k for row in rows for k in row)]))
        path = self.output / file
        temp = path.with_suffix(".tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (tuple, list, dict)) else v
                                 for k, v in row.items()})
        temp.replace(path)

    def fit_decoder(self, name, variant="full"):
        key = name, variant
        if key not in self.decoders:
            self.tick()
            e = self.encoders.get(name)
            start = perf_counter()
            decoder = Decoder(e, "native" if variant in ("full", "association_off") else variant,
                              association=variant != "association_off").fit(self.tick)
            self.decoders[key] = decoder
            self.decoder_baselines[key] = decoder.digest()
            self.decoder_seconds[key] = perf_counter() - start
        return self.decoders[key]

    def model(self, split, name, budget=72):
        family = "graph" if name == "relational" else "ridge"
        key = family, budget
        if key not in split.models:
            start = perf_counter()
            split.models[key] = TransitionModel(split.rows[:budget], OBJECTS, family)
            split.model_seconds[key] = perf_counter() - start
            self.model_baselines[split.seed, key] = state_digest(split.models[key])
        return split.models[key]

    def environment(self):
        self.tick()
        for name, source in self.config["trusted_checkpoints"].items():
            digest = sha(ROOT / PATHS[name])
            self.before[name] = digest
            if digest != source["sha256"]:
                raise RuntimeError(f"Checkpoint integrity preflight failed for {name}")
        self.splits = [prepare(item, self.config["compositions_per_depth"]) for item in self.config["task_splits"]]
        manifest = []
        for split in self.splits:
            inventory = {
                "seeds": split.settings, "root_partitions": split.world.roots,
                "training_episodes": [asdict(episode) for episode in split.episodes],
                "training_transitions": len(split.rows),
                "test_counts": {phase: sum(q.phase == phase for q in split.tests)
                                for phase in ("memory", "test", "switch")},
                "dream_queries": len(split.dream_tests),
                "heldout_keys": [dict(id=q.id, group=q.group, mode=q.mode, source=q.source, depth=q.depth,
                                      composition=q.composition, goal=q.goal, delay=q.delay)
                                 for q in (*split.tests, *split.dream_tests)],
            }
            manifest.append(inventory)
        self.json_file("design.json", manifest)
        self.completed.append(["environment", None])

    def setup(self):
        for name in ARCHITECTURES:
            self.tick()
            engine = load_engine(name, self.config)
            self.engines[name], self.encoders[name] = engine, NativeEncoder(engine)
            self.core_baselines[name] = protected(engine)
        self.encoders["reservoir"] = Reservoir()
        for name in TRAINED:
            self.fit_decoder(name)

    def observations(self, split, q, sensing):
        return perturb(prompt(q.mode, q.source, q.delay), sensing,
                       np.random.default_rng(seed_for(split.seed, q.group, sensing)),
                       self.config["corruption_rate"])

    def solve(self, split, q, name, stage, variant="full", policy="open", sensing="clean", budget=72,
              horizon=None, override=None, inference=False, tracing=False):
        self.tick()
        horizon = q.depth if horizon is None else horizon
        tokens = (prompt(q.mode, q.source, q.delay, "0") if variant == "matched_fillers"
                  else self.observations(split, q, sensing))
        decoder_variant = variant if variant in (*NATIVE_VARIANTS, "association_off", "cached_cue") else "full"
        started = perf_counter()
        model, cue, obj, decoder = None, None, None, None
        if name in TRAINED:
            model = override if override is not None else self.model(split, name, budget)
            decoder = self.fit_decoder(name, decoder_variant)
            cue, obj = decoder.decode(tokens, seed_for(split.seed, q.group, "shuffled") % 2, current_only=name == "current")
            belief = initial_belief(cue, obj)
        prep = perf_counter() - started
        before_action = perf_counter()
        selected, candidates, calls, feedback, executions = None, (), 1, 0, 0.
        calibrated, goal_score, uncertainty = None, None, None
        adaptive_events = []
        if name == "oracle":
            actions, actual, count = oracle_plan(split.world, q.mode, q.source, q.goal, horizon)
            predicted = actual
            search = perf_counter() - before_action
        elif name == "random":
            selected_random = random_plan(np.random.default_rng(seed_for(q.id, horizon, "random")), horizon)
            actions = selected_random.selected.actions
            search = perf_counter() - before_action
            actual = split.world.run(q.mode, q.source, actions)
            predicted, count = (), 1
        elif policy == "receding":
            arena_state = q.source

            def execute_one(action):
                nonlocal arena_state
                arena_state = split.world.transition(q.mode, arena_state, action)
                return event(OBJECT, arena_state)

            actions, predicted, actual, adaptive_events, count, search, executions = adaptive(
                model, belief, decoder, q.goal, horizon, execute_one, tracing)
            calls = feedback = len(actions)
        else:
            if policy == "greedy":
                selected, candidates = greedy(model, belief, q.goal, horizon)
            else:
                candidates = imagine(model, belief, horizon)
                selected = select(candidates, q.goal)
            search = perf_counter() - before_action
            actions, predicted = selected.actions, selected.symbols
            actual = split.world.run(q.mode, q.source, actions)
            count = len(candidates)
            goal_score, uncertainty = selected.goal_score(q.goal), selected.uncertainty
            calibration = split.calibration.get(name)
            if calibration is not None and variant == "full" and budget == 72:
                calibrated = float(calibration(goal_score, len(actions)))
        goal_hit = actual[-1] == q.goal
        predict_hit = predicted[-1] == q.goal if predicted else None
        mode_prediction = int(cue.argmax()) if cue is not None else q.mode if name == "oracle" else None
        object_prediction = int(obj.argmax()) if obj is not None else q.source if name == "oracle" else None
        if decoder is None:
            dimensions, recall_params, object_params, decoder_time = None, None, None, None
        else:
            dimensions, recall_params, object_params = decoder.counts
            decoder_time = self.decoder_seconds[name, decoder_variant]
        row = {
            "stage": stage, "world_seed": split.seed,
            "task_seed": split.settings["dream_seed" if stage == "dream" else "fixture_seed"],
            "scenario_id": q.id, "group_id": q.group, "query_type": q.phase, "composition": q.composition,
            "delay": q.delay, "depth": q.depth, "horizon": horizon, "condition": sensing,
            "method": name, "variant": variant, "policy": policy, "fit_transitions": budget if model is not None else 0,
            "mode": q.mode, "source": q.source, "goal": q.goal, "reachable": True,
            "complete_solution_seen_in_training": False, "actions": actions, "actual": actual, "predicted": predicted,
            "cue_scores": tuple(map(float, cue)) if cue is not None else None,
            "object_scores": tuple(map(float, obj)) if obj is not None else None,
            "recalled_mode": mode_prediction, "decoded_object": object_prediction,
            "memory_correct": mode_prediction == q.mode if mode_prediction is not None else None,
            "object_correct": object_prediction == q.source if object_prediction is not None else None,
            "selected_goal_score": goal_score, "calibrated_goal_score": calibrated, "uncertainty": uncertainty,
            "actual_success": goal_hit, "predicted_success": predict_hit,
            "disagreement": predict_hit != goal_hit if predict_hit is not None else None,
            "step_accuracy": accuracy(predicted, actual), "candidates": count, "planning_calls": calls,
            "feedback_observations": feedback, "observed_events": len(tokens) + feedback,
            "search_seconds": search, "feedback_seconds": executions, "encode_seconds": prep,
            "decoder_fit_seconds": decoder_time, "candidate_width": dimensions,
            "recall_parameters": recall_params, "object_parameters": object_params,
            "transition_parameters": model.parameters if model is not None else None,
            "transition_matrix_bytes": model.matrices.nbytes if model is not None else None,
            "transition_fit_seconds": split.model_seconds.get((model.family, budget)) if model is not None else None,
            "checkpoint_sha256": self.engines[name].checkpoint_sha if name in self.engines else None,
            "brain_seed": self.config["trusted_checkpoints"][ARCHITECTURES[name]]["brain_seed"]
            if name in ARCHITECTURES else None,
        }
        if inference:
            for probe_index, probe in enumerate(q.probes):
                real = split.world.run(q.mode, q.source, probe)
                forecast = fixed_rollout(model, belief, probe).symbols if model is not None else real if name == "oracle" else ()
                self.inference.append({
                    **{k: row[k] for k in ("world_seed", "scenario_id", "group_id", "composition", "depth", "method",
                                           "variant", "condition", "fit_transitions", "checkpoint_sha256")},
                    "probe": probe_index, "actions": probe, "actual": real, "predicted": forecast,
                    "direct_retrieval": False, "endpoint_correct": real[-1] == forecast[-1] if forecast else None,
                    "step_accuracy": accuracy(forecast, real), "complete_path_seen_in_training": False,
                })
            act = q.probes[0][:1]
            real = split.world.run(q.mode, q.source, act)
            forecast = fixed_rollout(model, belief, act).symbols if model is not None else real if name == "oracle" else ()
            self.inference.append({
                **{k: row[k] for k in ("world_seed", "scenario_id", "group_id", "composition", "depth", "method",
                                      "variant", "condition", "fit_transitions", "checkpoint_sha256")},
                "probe": "atomic", "actions": act, "actual": real, "predicted": forecast,
                "direct_retrieval": True, "endpoint_correct": real == forecast if forecast else None,
                "step_accuracy": accuracy(forecast, real), "complete_path_seen_in_training": True,
            })
        if tracing:
            return row, tokens, selected, candidates, adaptive_events
        self.records.append(row)
        self.trace_index[split.seed, q.id, stage, name, variant, policy, sensing, budget] = row
        return row

    def memory(self, split):
        for q in [q for q in split.tests if q.phase == "memory"]:
            for name in METHODS:
                self.solve(split, q, name, "memory")
                if name in ARCHITECTURES:
                    for variant in NATIVE_VARIANTS:
                        self.solve(split, q, name, "memory", variant=variant)
                if name in (*ARCHITECTURES, "reservoir"):
                    for variant in DIAGNOSTIC_VARIANTS:
                        self.solve(split, q, name, "memory", variant=variant)

    def composition(self, split):
        for name in TRAINED:
            self.tick()
            split.calibration[name] = calibrate(split, name, self.fit_decoder(name),
                                                self.model(split, name), self.config, self.tick)
            self.model_baselines[split.seed, ("validation_calibrator", name)] = state_digest(split.calibration[name])
        for q in [q for q in split.tests if q.phase == "test"]:
            for name in METHODS:
                self.solve(split, q, name, "composition", inference=True)
                if name in (*ARCHITECTURES, "reservoir"):
                    self.solve(split, q, name, "composition_diagnostics", variant="cached_cue")
                if name in TRAINED:
                    self.solve(split, q, name, "composition", policy="greedy")
                    for budget in self.config["world_budgets"]:
                        if budget != 72:
                            self.solve(split, q, name, "sample", budget=budget)

    def thinking_robustness(self, split):
        for q in [q for q in split.tests if q.phase in ("switch", "test")]:
            horizon = q.depth if q.phase == "switch" else q.depth + 1
            for name in METHODS:
                open_row = self.solve(split, q, name, "planning", horizon=horizon)
                if name in TRAINED:
                    receding = self.solve(split, q, name, "planning", policy="receding", horizon=horizon)
                    receding["recovery"] = receding["actual_success"] if not open_row["actual_success"] else None
                    receding["recovery_beyond_open_prefix"] = (receding["actual_success"]
                                                              if q.goal not in open_row["actual"] else None)
        for q in [q for q in split.tests if q.phase in ("memory", "test")]:
            for sensing in SENSING:
                for name in METHODS:
                    self.solve(split, q, name, "robustness", sensing=sensing)
                    if name in ARCHITECTURES:
                        self.solve(split, q, name, "robustness", sensing=sensing, variant="association_off")

    def dream(self, split):
        n = self.config["offline_base_transitions"]
        extra = self.config["offline_additional_transitions"]
        rng = np.random.default_rng(seed_for(split.seed, "offline_design"))
        base = split.rows[:n]
        if extra != len(base) or extra % 2:
            raise ValueError("Offline pilot requires equal replay and base size, with complete two-action paths")
        extra_templates = [(int(rng.integers(2)), int(rng.choice(split.world.roots["training"])),
                            (int(action), int(action))) for action in rng.integers(2, size=extra//2)]
        real = [split.world.episode(mode, source, actions) for mode, source, actions in extra_templates]
        real_rows = [item for ep in real for item in ep.rows()]
        replay = [base[i] for i in rng.permutation(len(base))]
        targets = [replay[i][-1] for i in rng.permutation(len(replay))]
        shuffled = [(*edge[:3], target) for edge, target in zip(replay, targets, strict=True)]
        for family in ("ridge", "graph"):
            model = self.model(split, "relational" if family == "graph" else "history", n)
            simulated = [Episode(mode, source, actions, model.sample(mode, source, actions, rng))
                         for mode, source, actions in extra_templates]
            simulated_rows = [item for ep in simulated for item in ep.rows()]
            arms = {"no_offline": [], "real_replay": replay, "generated": simulated_rows,
                    "additional_real": real_rows, "shuffled_replay": shuffled}
            for arm, added in arms.items():
                self.tick()
                fitted = TransitionModel([*base, *added], OBJECTS, family)
                split.dream_models[family, arm] = fitted
                self.model_baselines[split.seed, ("dream", family, arm)] = state_digest(fitted)
                split.offline_data[family, arm] = added
            self.offline_log.append({
                "world_seed": split.seed, "family": family, "base_transitions": base,
                "generated_episodes": [asdict(item) for item in simulated],
                "additional_real_episodes": [asdict(item) for item in real],
                "added_transitions": arms,
            })
        for q in split.dream_tests:
            for name in TRAINED:
                family = "graph" if name == "relational" else "ridge"
                for arm in OFFLINE:
                    self.solve(split, q, name, "dream", variant=arm, budget=n if arm == "no_offline" else n+extra,
                               override=split.dream_models[family, arm])

    def pack_future(self, future, choice, goal, calibrator):
        probability = future.goal_score(goal)
        return {
            "actions": future.actions, "predicted_objects": future.symbols,
            "object_scores_per_step": [p.tolist() for p in future.distributions],
            "goal_score": probability,
            "calibrated_goal_score": float(calibrator(probability, len(future.actions))) if calibrator is not None else None,
            "terminal_entropy": future.uncertainty, "selected": future.actions == choice.actions,
        }

    def trace(self, split, q, stage, sensing="clean"):
        self.tick()
        examples = []
        observations = {}
        for name in (*ARCHITECTURES, "history", "reservoir", "relational"):
            if stage == "dream":
                policies = (("no_offline", "open"), ("generated", "open"), ("real_replay", "open"),
                            ("additional_real", "open"), ("shuffled_replay", "open"))
            elif stage == "planning":
                policies = (("full", "open"), ("full", "receding"))
            elif stage == "robustness" and name in ARCHITECTURES:
                policies = (("full", "open"), ("association_off", "open"))
            else:
                policies = (("full", "open"),)
            for variant, policy in policies:
                family = "graph" if name == "relational" else "ridge"
                budget = (24 if variant == "no_offline" else 48) if stage == "dream" else 72
                override = split.dream_models[family, variant] if stage == "dream" else None
                original = self.trace_index[split.seed, q.id, stage, name, variant, policy, sensing, budget]
                row, tokens, selected, candidates, replans = self.solve(
                    split, q, name, stage, variant, policy, sensing, budget,
                    horizon=original["horizon"], override=override, tracing=True)
                for field in ("actions", "actual", "predicted", "actual_success"):
                    if row[field] != original[field]:
                        raise RuntimeError(f"Trace differs from the recorded query for {q.id}/{name}/{field}")
                calibrator = split.calibration.get(name) if variant == "full" and budget == 72 else None
                calls = []
                if selected:
                    calls.append({
                        "criterion": "max learned terminal goal score, then shortest and lexicographic",
                        "selected_actions": selected.actions,
                        "candidates": [self.pack_future(item, selected, q.goal, calibrator) for item in candidates],
                    })
                for i, (choice, options, observed) in enumerate(replans, 1):
                    calls.append({
                        "criterion": "max learned terminal goal score, then shortest and lexicographic",
                        "committed_action": choice.actions[0], "actual_object": observed,
                        "observed_event": event(OBJECT, observed), "step": i,
                        "prediction_error": choice.symbols[0] != observed,
                        "selected_actions": choice.actions,
                        "candidates": [self.pack_future(item, choice, q.goal, calibrator) for item in options],
                    })
                native = {"status": "unavailable", "reason": "Conventional baseline has no native neural state."}
                if name in ARCHITECTURES:
                    enabled = variant != "association_off"
                    reference = f"{name}/association_{'on' if enabled else 'off'}"
                    if reference not in observations:
                        enc = self.encoders[name]
                        observations[reference] = {
                            "temporal_prompt": capture_events(enc, tokens, enabled),
                            "initial_object_readout": capture_events(enc, tokens[-1:], enabled),
                        }
                    feedback = [capture_events(self.encoders[name], (event(OBJECT, observed),), enabled)[0]
                                for observed in row["actual"]] if policy == "receding" else []
                    native = {"status": "available", "prompt_ref": reference,
                              "feedback_one_event_reads": feedback}
                examples.append({
                    "method": name, "variant": variant, "policy": policy, "checkpoint_sha256": row["checkpoint_sha256"],
                    "cue_retrieval": {"decoded_mode": row["recalled_mode"], "scores": row["cue_scores"],
                                      "correct": row["memory_correct"]},
                    "native": native, "planning_calls": calls, "executed_actions": row["actions"],
                    "actual_objects": row["actual"], "predicted_objects": row["predicted"],
                    "prediction_error_per_step": [p != y for p, y in zip(row["predicted"], row["actual"], strict=True)],
                    "success": row["actual_success"], "disagreement": row["disagreement"],
                    "learned_dynamics_nominal_budget": row["fit_transitions"],
                    "offline_training_rows": split.offline_data.get((family, variant)) if stage == "dream" else None,
                })
        # Evaluator-side documentation only; the learners never receive this witness.
        witness = split.world.episode(q.mode, q.source, q.solutions[0])
        witness_edges = set(witness.rows())
        relevant = [asdict(ep) for ep in split.episodes if witness_edges.intersection(ep.rows())]
        keys = [entry for entry in self.offline_log if entry["world_seed"] == split.seed] if stage == "dream" else []
        filename = f"demos/{stage}-{q.id.replace(':','-')}-{sensing}.json"
        self.json_file(filename, {
            "schema": SCHEMA, "experiment": self.config["experiment"],
            "task_seed": split.settings["dream_seed" if stage == "dream" else "fixture_seed"],
            "world_seed": split.seed, "stage": stage, "scenario_id": q.id, "group_id": q.group,
            "composition": q.composition, "full_composition_seen_in_training": False,
            "mode": q.mode, "source": q.source, "goal": q.goal, "memory_delay": q.delay,
            "observed_prompt": self.observations(split, q, sensing), "condition": sensing,
            "training_experiences_on_witness_edges": relevant,
            "evaluator_witness": asdict(witness), "offline_experience": keys,
            "imagined_native_activity": {"status": "unavailable", "reason": "Planning propagates the learned object belief."},
            "native_observations": observations, "runs": examples,
        }, compact=True)
        self.traces.append(filename)

    def export(self, include_dream=False):
        already = set()
        stage = "dream" if include_dream else "planning"
        choices = [(split, q) for split in self.splits
                   for q in (split.dream_tests if include_dream else split.tests) if q.composition.startswith("unseen-")]
        # Find matched demos covering both observed outcomes for the neural candidates.
        for outcome in (True, False):
            if include_dream and outcome is False:
                continue
            variant, budget = ("generated", 48) if include_dream else ("full", 72)

            def hits(item):
                split, q = item
                return sum(self.trace_index[split.seed, q.id, stage, name, variant, "open", "clean", budget]["actual_success"]
                           == outcome for name in ARCHITECTURES)

            candidates = [item for item in choices if item[1].id not in already]
            if candidates:
                split, q = max(candidates, key=lambda item: (hits(item), item[1].depth))
                already.add(q.id)
                self.trace(split, q, stage)
        if not include_dream:
            split = self.splits[0]
            q = next(q for q in split.tests if q.phase == "memory" and q.delay == 8)
            self.trace(split, q, "robustness", sensing="corrupted")

    def audit(self):
        after = {name: sha(ROOT / PATHS[name]) for name in self.config["trusted_checkpoints"]}
        intact = all(after[name] == data["sha256"] for name, data in self.config["trusted_checkpoints"].items())
        for name, engine in self.engines.items():
            after_parent = state_digest(engine.parent)
            after_protected = protected(engine)
            self.integrity.append({
                "kind": "native_parent", "method": name, "before": engine.parent_digest, "after": after_parent,
                "protected_before": self.core_baselines[name], "protected_after": after_protected,
                "unchanged": after_parent == engine.parent_digest and after_protected == self.core_baselines[name],
            })
        for (name, variant), decoder in self.decoders.items():
            before = self.decoder_baselines[name, variant]
            after_decoder = decoder.digest()
            self.integrity.append({"kind": "readout", "method": name, "variant": variant, "before": before,
                                   "after": after_decoder, "unchanged": before == after_decoder})
        for split in self.splits:
            collections = list(split.models.items()) + [(("dream", *key), model)
                                                        for key, model in split.dream_models.items()]
            collections += [(("validation_calibrator", name), model) for name, model in split.calibration.items()]
            for key, model in collections:
                before = self.model_baselines[split.seed, key]
                digest = state_digest(model)
                self.integrity.append({"kind": "world_model_or_calibrator", "world_seed": split.seed, "variant": key,
                                       "before": before, "after": digest, "unchanged": before == digest})
        return after, intact and all(row["unchanged"] for row in self.integrity)

    def finish(self, status, error):
        from noesis_metrics import comparisons, criterion_results, inference_comparisons, summarize
        summary = list(summarize(self.records))
        self.csv_file("queries.csv", self.records, ["world_seed", "scenario_id", "stage", "method"])
        self.csv_file("summary.csv", summary, ["stage", "method", "variant", "policy"])
        self.csv_file("inference.csv", self.inference, ["world_seed", "scenario_id", "method", "depth"])
        self.csv_file("paired_comparisons.csv", [*comparisons(self.records), *inference_comparisons(self.inference)],
                      ["world_seed", "scenario_id", "method"])
        for file, stage in (("memory", "memory"), ("generalization", "composition"), ("planning", "planning"),
                            ("robustness", "robustness"), ("sample_efficiency", "sample"),
                            ("composition_diagnostics", "composition_diagnostics")):
            filtered = [row for row in summary if row["stage"] == stage]
            if file == "generalization":
                by_key = {(r["method"], r["policy"], r["variant"]): r["actual_success"]
                          for r in filtered if r["composition"] == "familiar"}
                for row in filtered:
                    if row["composition"] == "unseen":
                        reference = by_key.get((row["method"], row["policy"], row["variant"]))
                        row["familiar_minus_unseen"] = reference - row["actual_success"] if reference is not None else None
            self.csv_file(file+".csv", filtered, ["stage", "method", "variant"])
        self.csv_file("ablations.csv", [r for r in summary if r["variant"] in (*NATIVE_VARIANTS, *DIAGNOSTIC_VARIANTS, "association_off")],
                      ["stage", "method", "variant"])
        dream = [r for r in summary if r["stage"] == "dream"]
        if dream:
            self.csv_file("dream_learning.csv", dream, ["stage", "method", "variant"])
        if self.offline_log:
            self.json_file("offline_experience.json", self.offline_log, compact=True)
        after, intact = self.audit()
        self.csv_file("integrity.csv", self.integrity, ["kind", "method", "unchanged"])
        if not intact and status == "completed":
            status, error = "error", "Integrity audit failed"
        schedule = [["environment", None]] + [[stage, item["world_seed"]] for stage in STAGES[1:]
                                               for item in self.config["task_splits"]]
        self.json_file("decision.json", {
            "experiment": "COGNITION-0004", "status": status, "complete": status == "completed", "error": error,
            "elapsed_seconds": perf_counter()-self.start, "budget_seconds": self.config["budget_seconds"],
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "completed_blocks": self.completed, "incomplete_blocks": [item for item in schedule if item not in self.completed],
            "queries": len(self.records), "inference_rows": len(self.inference), "traces": self.traces,
            "milestones": criterion_results(self.records, self.inference, self.config),
            "checkpoint_before": self.before, "checkpoint_after": after, "checkpoint_and_parameter_integrity": intact,
            "python": platform.python_version(), "numpy": np.__version__,
        })

    def run(self):
        status, error = "completed", None
        try:
            self.json_file("config.json", self.config)
            self.environment()
            self.setup()
            for stage in STAGES[1:]:
                for split in self.splits:
                    self.tick()
                    getattr(self, stage)(split)
                    self.completed.append([stage, split.seed])
                    print(f"{stage} world {split.seed} completed at {perf_counter()-self.start:.2f}s", flush=True)
                if stage == "thinking_robustness":
                    self.export()
                elif stage == "dream":
                    self.export(include_dream=True)
        except Deadline:
            status = "budget_exceeded"
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.finish(status, error)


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
    output = HERE / "results" / stamp
    output.mkdir(exist_ok=False)
    print(f"Writing {output.relative_to(ROOT)}", flush=True)
    Pilot(config, output).run()


if __name__ == "__main__":
    main()
