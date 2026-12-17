#!/usr/bin/env python3
"""MNEMOSYNE diagnosis, bounded memory and unchanged NOESIS replay."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import importlib.util
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "COGNITION-0004"
OLD_RUN = OLD / "results/20261217-025841-378845"
sys.path[:0] = [str(ROOT), str(HERE), str(OLD)]
spec = importlib.util.spec_from_file_location("mnemosyne_noesis", OLD / "experiment.py")
noesis = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = noesis
spec.loader.exec_module(noesis)

from diagnose import probe
from memory_protocol import EventMemory, MemoryDecoder, binding_trials, run_binding
from noesis_world import CUE, INTERVENING, OBJECT, event, prompt
from sensors import ARCHITECTURES, protected
from src.cognition.logos import PATHS, sha, state_digest

SCHEMA = "genesis.cognition.mnemosyne/1"
ARMS = ("full", "reset", "shuffled", "cached_cue", "persistent", "associative_unkeyed", "slow_decay", "always_write")
MEMORY_ARMS = ("persistent", "associative_unkeyed", "slow_decay", "always_write")


def avg(items):
    items = [x for x in items if x is not None]
    return mean(items) if items else None


def by(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


class Pilot(noesis.Pilot):
    def __init__(self, config, output):
        super().__init__(config, output)
        with (OLD_RUN / "queries.csv").open() as file:
            self.archive = {(r["world_seed"], r["scenario_id"], r["stage"], r["method"], r["variant"], r["policy"],
                             r["condition"], r["fit_transitions"]): r for r in csv.DictReader(file)}
        self.arm = "full"
        self.partition = "historical"
        self.memory_models, self.memory_digests, self.memory_seconds = {}, {}, {}
        self.diagnostics, self.retention, self.binding, self.verification = [], [], [], []
        self.predefined = {}
        self.completed = []
        self.minimum_stages = ["design", "diagnosis", "memory_learning", "retention", "binding", "historical", "fresh", "telemetry"]

    def fit_decoder(self, name, variant="full"):
        original = super().fit_decoder(name, self.arm if self.arm in ("reset", "shuffled", "cached_cue")
                                       and name in ARCHITECTURES else variant)
        if self.arm in MEMORY_ARMS and name in self.memory_models:
            return MemoryDecoder(self.memory_models[name], self.arm)
        return original

    def design(self):
        self.before = {name: sha(ROOT / PATHS[name]) for name in self.config["trusted_checkpoints"]}
        if any(self.before[name] != x["sha256"] for name, x in self.config["trusted_checkpoints"].items()):
            raise RuntimeError("Trusted checkpoint pin failed")
        self.predefined = {key: [noesis.prepare(s, self.config["compositions_per_depth"]) for s in self.config[seeds]]
                           for key, seeds in (("historical", "task_splits"), ("fresh", "fresh_splits"))}
        self.splits = [world for suite in self.predefined.values() for world in suite]
        if len({s.seed for s in self.splits}) != len(self.splits):
            raise ValueError("Worlds must be independent between historical and fresh partitions")
        self.json_file("split_manifest.json", {key: [
            {"seeds": s.settings, "roots": s.world.roots, "training": [noesis.asdict(e) for e in s.episodes],
             "queries": [noesis.asdict(q) for q in s.tests]} for s in splits]
            for key, splits in self.predefined.items()})

    def diagnose(self):
        self.setup()
        for name in ARCHITECTURES:
            original = self.fit_decoder(name)
            self.diagnostics.extend(probe(name, self.encoders[name], original, self.config, self.tick))
            self.diagnostics.append({"candidate": name, "type": "unavailable",
                                     "representation": "ungated_associative_candidate",
                                     "reason": "The reused native sensor exposes the forwarded reconstruction."})
            for split in self.predefined["historical"]:
                for candidate in (q for q in split.tests if q.phase == "memory"):
                    outcomes = []
                    for arm in ("full", "reset", "shuffled", "cached_cue"):
                        details = self.evaluate(split, candidate, name, "memory", arm)
                        outcomes.append((arm, details["memory_correct"], details["actual_success"]))
                    self.diagnostics.extend({"candidate": name, "type": "historical_reproduction", "partition": "historical",
                                             "scenario_id": candidate.id, "delay": candidate.delay, "decoder": arm,
                                             "recall_correct": recall, "actual_success": success}
                                            for arm, recall, success in outcomes)
            print(f"Diagnosed {name} at {perf_counter()-self.start:.1f}s", flush=True)

    def memory_learning(self):
        for name in (*ARCHITECTURES, "reservoir", "history"):
            started = perf_counter()
            learned = EventMemory(self.encoders.get(name), self.fit_decoder(name), self.config["slow_decay"])
            for gate, cutoff, correct, n in learned.gate_validation():
                self.diagnostics.append({"candidate": name, "type": "gate_validation", "decoder": gate,
                                         "gate_threshold": cutoff, "accuracy": correct/n, "n": n})
            self.memory_models[name] = learned
            self.memory_digests[name] = state_digest(learned.weights())
            self.memory_seconds[name] = perf_counter()-started

    def test_retention(self):
        seeds = (self.config["diagnostic_seeds"]["test"], *self.config["retrieval_seeds"])
        for seed in seeds:
            rng = np.random.default_rng(seed)
            for trial in range(6):
                fillers = tuple(event(INTERVENING, int(p)) for p in rng.integers(8, 16,
                                                                                  size=max(self.config["diagnostic_delays"])))
                for delay in self.config["diagnostic_delays"]:
                    self.tick()
                    for mode in (0, 1):
                        observations = (event(CUE, mode), *fillers[:delay])
                        for name, model in self.memory_models.items():
                            for arm in ("persistent", "always_write", "slow_decay"):
                                start = perf_counter()
                                p, state, _ = model.replay(observations, arm)
                                self.retention.append({"candidate": name, "arm": arm, "delay": delay, "seed": seed,
                                                       "trial": trial, "mode": mode, "recall_correct": int(p.argmax()) == mode,
                                                       "write_count": state.writes, "seconds": perf_counter()-start})
                            self.retention.append({"candidate": name, "arm": "reset", "delay": delay, "seed": seed,
                                                   "trial": trial, "mode": mode, "recall_correct": mode == 0})
                            p, _, _ = model.replay((event(CUE, trial % 2), *fillers[:delay]), "persistent")
                            self.retention.append({"candidate": name, "arm": "shuffled", "delay": delay, "seed": seed,
                                                   "trial": trial, "mode": mode, "recall_correct": int(p.argmax()) == mode})
                            p = model.scores(model.value(observations[0]))
                            self.retention.append({"candidate": name, "arm": "explicit_cue_time", "delay": delay, "seed": seed,
                                                   "trial": trial, "mode": mode, "recall_correct": int(p.argmax()) == mode})

    def test_binding(self):
        for seed in self.config["retrieval_seeds"]:
            for trial in binding_trials(seed, self.config["capacity_loads"]):
                self.tick()
                for name, model in self.memory_models.items():
                    arms = ("explicit_history", "associative") if name == "history" else ("associative", "single")
                    for arm in arms:
                        start = perf_counter()
                        result = run_binding(model, trial, arm)
                        self.binding.append({"candidate": name, "arm": arm, "seed": seed, "trial": trial.trial,
                                             "load": trial.load, "condition": trial.condition, "target": trial.target,
                                             "address": trial.address, "query": trial.visible_query,
                                             "seconds": perf_counter()-start, **result})

    def evaluate(self, split, q, name, stage, arm, policy="open", condition="clean", horizon=None, inference=False):
        self.tick()
        self.arm = arm
        row = self.solve(split, q, name, stage, policy=policy, sensing=condition, horizon=horizon, inference=inference)
        if arm != "full":
            row["calibrated_goal_score"] = None
        row["partition"] = self.partition
        row["memory_arm"] = arm
        if arm in MEMORY_ARMS:
            memory = self.memory_models[name]
            row["gate_style"] = memory.gate_style
            row["gate_threshold"] = memory.threshold
            row["gate_parameters"] = memory.gates[memory.gate_style].weights.size
            row["memory_readout_parameters"] = memory.readout.weights.size
            row["memory_fit_seconds"] = self.memory_seconds[name]
            row["persistent_value_bytes"] = 8*memory.width
        if self.partition == "historical" and arm not in MEMORY_ARMS:
            key = (str(split.seed), q.id, stage, name, "full" if arm == "full" else arm, policy, condition,
                   str(row["fit_transitions"]))
            previous = self.archive.get(key)
            if previous is not None:
                unchanged = all(json.loads(previous[field]) == list(row[field]) for field in ("actions", "actual"))
                unchanged &= previous["memory_correct"] == (str(row["memory_correct"]) if row["memory_correct"] is not None else "")
                self.verification.append({"scenario_id": q.id, "candidate": name, "arm": arm,
                                          "stage": stage, "policy": policy, "condition": condition, "matches": unchanged})
                if not unchanged:
                    raise RuntimeError(f"Historical replay changed {key}")
        if inference:
            for part in self.inference[-3:]:
                part.update(partition=self.partition, memory_arm=arm)
        self.arm = "full"
        return row

    def cognition(self, splits, partition):
        self.partition = partition
        for split in splits:
            # Fit calibration only on validation roots, with each decoder's permitted inputs.
            for name in (*ARCHITECTURES, "history", "relational", "current", "reservoir"):
                self.arm = "full"
                self.tick()
                split.calibration[name] = noesis.calibrate(split, name, self.fit_decoder(name),
                                                            self.model(split, name), self.config, self.tick)
                self.model_baselines[split.seed, ("validation_calibrator", name)] = state_digest(split.calibration[name])
            for q in split.tests:
                for name in (*ARCHITECTURES, "history", "relational", "current", "reservoir"):
                    arms = ARMS if name in ARCHITECTURES else ("full", "persistent") if name == "reservoir" else ("full",)
                    for arm in arms:
                        if q.phase == "memory":
                            # The diagnosis stage already reproduced these historical controls.
                            if partition != "historical" or arm not in ("full", "reset", "shuffled", "cached_cue") or name not in ARCHITECTURES:
                                self.evaluate(split, q, name, "memory", arm)
                        elif q.phase == "test":
                            self.evaluate(split, q, name, "composition", arm,
                                          inference=arm in ("full", "persistent", "cached_cue"))
                            if arm in ("full", "persistent"):
                                for policy in ("open", "receding"):
                                    self.evaluate(split, q, name, "planning", arm, policy, horizon=q.depth+1)
                        elif arm in ("full", "persistent", "cached_cue"):
                            for policy in ("open", "receding"):
                                self.evaluate(split, q, name, "planning", arm, policy)
                    if q.phase in ("memory", "test"):
                        for sensory in ("clean", "missing", "corrupted", "irrelevant"):
                            if name in ARCHITECTURES:
                                for arm in ("full", "persistent"):
                                    self.evaluate(split, q, name, "robustness", arm, condition=sensory)
                            elif name in ("history", "relational"):
                                self.evaluate(split, q, name, "robustness", "full", condition=sensory)
            print(f"{partition} workbench {split.seed} replayed at {perf_counter()-self.start:.1f}s", flush=True)

    def export(self):
        split = self.predefined["fresh"][0]
        success = {(r["scenario_id"], r["memory_arm"]): r["actual_success"] for r in self.records
                   if r["world_seed"] == split.seed and r["stage"] == "composition" and r["method"] == "AEON-S2-K1"}
        scenarios = [q for q in split.tests if q.composition.startswith("unseen-")]
        q = max(scenarios, key=lambda q: (success.get((q.id, "persistent"), False)
                                        and not success.get((q.id, "full"), False), q.depth))
        for sensory in ("clean", "missing"):
            runs = []
            for name in ARCHITECTURES:
                tokens = self.observations(split, q, sensory)
                native = noesis.capture_events(self.encoders[name], tokens)
                for arm in ("full", "persistent"):
                    self.arm = arm
                    self.tick()
                    row, replayed, selected, futures, _ = self.solve(split, q, name, "composition", sensing=sensory, tracing=True)
                    self.arm = "full"
                    record = next(r for r in self.records if r["world_seed"] == split.seed and
                                  r["scenario_id"] == q.id and r["method"] == name and r["memory_arm"] == arm
                                  and r["stage"] == ("composition" if sensory == "clean" else "robustness")
                                  and r["condition"] == sensory)
                    if tuple(record["actions"]) != tuple(row["actions"]) or record["actual_success"] != row["actual_success"]:
                        raise RuntimeError("Trace disagrees with query")
                    if arm == "persistent":
                        scores, state, writes = self.memory_models[name].replay(tokens, arm, trace=True)
                        if tuple(scores) != row["cue_scores"]:
                            raise RuntimeError("Memory trace disagrees with retrieval")
                        measurements = {"status": "available", "gate_training": self.memory_models[name].gate_style,
                                        "updates": writes, "retrieved": None if state.retrieve() is None else state.retrieve().tolist(),
                                        "query": "read retained context for the currently observed workbench object",
                                        "similarity": {"status": "unavailable", "reason": "Single-state read."}}
                    else:
                        measurements = {"status": "unavailable", "reason": "No added memory."}
                    runs.append({"architecture": name, "checkpoint": row["checkpoint_sha256"], "arm": arm,
                                 "continuous_native_events": native,
                                 "memory": measurements, "recall_correct": row["memory_correct"], "cue_scores": row["cue_scores"],
                                 "futures": [self.pack_future(f, selected, q.goal, None) for f in futures],
                                 "selected_actions": row["actions"], "actual": row["actual"], "success": row["actual_success"]})
            file = f"demos/{sensory}-{q.id.replace(':','-')}.json"
            self.json_file(file, {"schema": SCHEMA, "scenario_id": q.id, "world_seed": split.seed,
                                  "observations": tokens, "condition": sensory, "goal": q.goal,
                                  "delay": q.delay, "runs": runs,
                                  "provenance": "Continuous native measurement and additive fresh-frame encodings have distinct execution paths."},
                           compact=True)
            self.traces.append(file)

    def export_bindings(self):
        for desired, condition in ((True, "distractor"), (False, "corrupted")):
            result = next((row for row in self.binding if row["candidate"] == "AEON"
                           and row["arm"] == "associative" and row["load"] == 8
                           and row["condition"] == condition and row["recall_correct"] == desired), None)
            if result is None:
                continue
            trial = next(t for t in binding_trials(result["seed"], self.config["capacity_loads"])
                         if t.load == result["load"] and t.trial == result["trial"] and t.condition == condition)
            runs = []
            for name in ARCHITECTURES:
                memory = self.memory_models[name]
                traced = run_binding(memory, trial, "associative", trace=True)
                expected = next(r for r in self.binding if r["candidate"] == name and r["arm"] == "associative"
                                and r["seed"] == trial.seed and r["trial"] == trial.trial and r["load"] == trial.load
                                and r["condition"] == trial.condition)
                if any(traced[field] != expected[field] for field in ("prediction", "recall_correct", "item_correct")):
                    raise RuntimeError("Associative trace differs from recorded trial")
                encoder = self.encoders[name]
                observed = [{"address_tokens": None if address is None else event(OBJECT, address),
                             "value_frame": noesis.capture_events(encoder, (token,))[0]}
                            for address, token in trial.frames]
                runs.append({"architecture": name, "checkpoint": self.engines[name].checkpoint_sha,
                             "fresh_frame_events": observed, "result": traced})
            file = f"demos/binding-{condition}-{trial.seed}-{trial.trial}.json"
            self.json_file(file, {"schema": SCHEMA, "condition": condition, "load": trial.load,
                                  "query": trial.visible_query, "target": trial.target, "target_address": trial.address,
                                  "trial": trial.trial, "seed": trial.seed, "binding_runs": runs}, compact=True)
            self.traces.append(file)

    def summary(self):
        keys = ("partition", "stage", "method", "memory_arm", "policy", "condition", "evaluation_group", "delay")
        expanded = []
        for row in self.records:
            expanded.append({**row, "evaluation_group": row["composition"], "delay": 0})
            if row["composition"].startswith("unseen-"):
                expanded.append({**row, "evaluation_group": "unseen", "delay": 0})
            elif row["query_type"] == "memory":
                expanded.append({**row, "evaluation_group": "memory_delay"})
        for group, rows in sorted(by(expanded, keys).items()):
            paired = by(rows, ("world_seed", "group_id"))
            pairs = [pair for pair in paired.values() if len(pair) == 2]
            yield {
                **dict(zip(keys, group)), "n": len(rows), "successes": sum(r["actual_success"] for r in rows),
                "pairs": len(pairs), "both_successful": sum(all(p["actual_success"] for p in pair) for pair in pairs),
                **{key: avg([r[key] for r in rows]) for key in ("actual_success", "memory_correct", "object_correct",
                                                              "disagreement", "step_accuracy", "search_seconds",
                                                              "feedback_observations", "encode_seconds")},
            }

    def metrics(self, rows):
        result = {}
        thresholds = self.config["thresholds"]
        for name in ARCHITECTURES:
            def recall(delay):
                return avg([r["recall_correct"] for r in self.retention if r["candidate"] == name and
                            r["arm"] == "persistent" and r["delay"] == delay])

            def data(stage, group, arm="persistent", condition="clean"):
                return next((r for r in rows if r["partition"] == "fresh" and r["stage"] == stage and
                             r["evaluation_group"] == group and r["method"] == name and r["memory_arm"] == arm
                             and r["policy"] == "open" and r["condition"] == condition), {})

            decision = data("memory", "mode-pair")
            unseen = data("composition", "unseen")
            familiar = data("composition", "familiar")
            recent = [recall(d) for d in (2, 4, 8, 16)]
            present = decision.get("memory_correct")
            reset = data("memory", "mode-pair", "reset").get("memory_correct")
            shuffled = data("memory", "mode-pair", "shuffled").get("memory_correct")
            before = data("robustness", "mode-pair").get("actual_success")
            after = data("robustness", "mode-pair", condition="irrelevant").get("actual_success")
            interference = avg([r["recall_correct"] for r in self.binding if r["candidate"] == name and r["arm"] == "associative"
                                and r["load"] == 8 and r["condition"] in ("distractor", "conflict")])
            values = {
                "immediate": recall(0), "delay_2_to_16": min(recent) if all(v is not None for v in recent) else None,
                "delay_32": recall(32), "history_margin": present-max(reset, shuffled)
                if all(v is not None for v in (present, reset, shuffled)) else None,
                "memory_decision": decision.get("actual_success"), "unseen_composition": unseen.get("actual_success"),
                "gap": familiar["actual_success"] - unseen["actual_success"] if familiar and unseen else None,
                "load8_interference": interference,
                "interference_drop": before-after if before is not None and after is not None else None,
            }
            result[name] = {k: {"value": v, "threshold": thresholds[k], "met": None if v is None else
                                 (v <= thresholds[k] if k in ("gap", "interference_drop") else v >= thresholds[k])}
                            for k, v in values.items()}
        return result

    def comparison_rows(self):
        keys = ("partition", "world_seed", "scenario_id", "stage", "policy", "condition")
        for group, rows in by(self.records, keys).items():
            index = {(r["method"], r["memory_arm"]): r for r in rows}
            for row in rows:
                if row["method"] not in ARCHITECTURES or row["memory_arm"] != "persistent":
                    continue
                for method, arm in ((row["method"], "full"), (row["method"], "reset"), (row["method"], "shuffled"),
                                    (row["method"], "cached_cue"), ("history", "full"), ("relational", "full")):
                    other = index.get((method, arm))
                    if other:
                        yield {**dict(zip(keys, group)), "candidate": row["method"], "baseline": method,
                               "baseline_arm": arm, "delta_success": row["actual_success"]-other["actual_success"],
                               "delta_recall": row["memory_correct"]-other["memory_correct"]}

    def finish(self, status, error):
        summaries = list(self.summary())
        checks, intact = self.audit()
        for method, before in self.memory_digests.items():
            after = state_digest(self.memory_models[method].weights())
            self.integrity.append({"kind": "memory_weights", "method": method, "before": before, "after": after,
                                   "unchanged": before == after})
            intact &= before == after
        integrity = intact and all(r["matches"] for r in self.verification)
        if not integrity and status == "completed":
            status, error = "error", "Integrity check failed"
        files = {
            "diagnostics": self.diagnostics, "memory_retention": self.retention,
            "memory_capacity": [r for r in self.binding if r["condition"] == "clean"],
            "interference": [r for r in self.binding if r["condition"] in ("distractor", "conflict")],
            "retrieval": [r for r in self.binding if r["condition"] in ("clean", "partial", "corrupted")],
            "ablations": [r for r in summaries if r["memory_arm"] in ("reset", "shuffled", "always_write",
                                                                     "slow_decay", "cached_cue")],
            "noesis_regression": [r for r in summaries if r["partition"] == "historical"],
            "heldout_generalization": [r for r in summaries if r["partition"] == "fresh"],
            "queries": self.records, "paired_comparisons": list(self.comparison_rows()), "summary": summaries,
            "inference": self.inference, "integrity": self.integrity, "historical_verification": self.verification,
        }
        for name, rows in files.items():
            if rows:
                self.csv_file(name+".csv", rows, list(rows[0]))
        scores = self.metrics(summaries)
        accepted = [name for name, targets in scores.items() if all(t["met"] for t in targets.values())] if integrity else []
        self.json_file("decision.json", {
            "experiment": self.config["experiment"], "status": status, "complete": status == "completed", "error": error,
            "elapsed_seconds": perf_counter()-self.start, "budget_seconds": self.config["budget_seconds"],
            "checkpoints_before": self.before, "checkpoints_after": checks, "integrity": integrity,
            "completed_stages": self.completed, "incomplete_stages": [s for s in self.minimum_stages if s not in self.completed],
            "milestones": scores, "passing_hybrid_candidates": accepted,
            "original_neural_checkpoint_retraining": False, "dream_replay_deferred": True,
            "traces": self.traces, "query_count": len(self.records), "reproduction_count": len(self.verification),
        })

    def run(self):
        status, error = "completed", None
        try:
            self.json_file("config.json", self.config)
            stages = (("design", self.design), ("diagnosis", self.diagnose), ("memory_learning", self.memory_learning),
                      ("retention", self.test_retention), ("binding", self.test_binding),
                      ("historical", lambda: self.cognition(self.predefined["historical"], "historical")),
                      ("fresh", lambda: self.cognition(self.predefined["fresh"], "fresh")),
                      ("telemetry", lambda: (self.export(), self.export_bindings())))
            for stage, execute in stages:
                self.tick()
                execute()
                self.completed.append(stage)
                print(f"{stage} complete at {perf_counter()-self.start:.1f}s", flush=True)
        except noesis.Deadline:
            status = "budget_exceeded"
        except Exception as exc:
            status, error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.finish(status, error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-seconds", type=float)
    parser.add_argument("--export-bindings", type=Path)
    args = parser.parse_args()
    if args.export_bindings:
        output = args.export_bindings
        decision = json.loads((output / "decision.json").read_text())
        if not decision["complete"] or not decision["integrity"]:
            parser.error("binding replay requires a completed, integrity-checked run")
        config = json.loads((output / "config.json").read_text())
        pilot = Pilot(config, output)
        pilot.setup()
        pilot.memory_learning()
        for filename in ("interference.csv", "retrieval.csv"):
            with (output / filename).open() as stream:
                for row in csv.DictReader(stream):
                    if row["condition"] not in ("distractor", "corrupted"):
                        continue
                    for key in ("seed", "trial", "load", "prediction"):
                        row[key] = int(row[key])
                    for key in ("recall_correct", "item_correct"):
                        row[key] = row[key] == "True"
                    pilot.binding.append(row)
        start = perf_counter()
        pilot.export_bindings()
        decision["traces"] = list(dict.fromkeys([*decision["traces"], *pilot.traces]))
        decision["associative_trace_export_seconds"] = perf_counter()-start
        pilot.json_file("decision.json", decision)
        return
    config = json.loads((HERE / "config.json").read_text())
    if args.budget_seconds is not None:
        if not np.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
            parser.error("budget must be a positive finite value")
        config["budget_seconds"] = args.budget_seconds
    output = HERE / "results" / datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(exist_ok=False)
    print(f"Writing {output.relative_to(ROOT)}", flush=True)
    Pilot(config, output).run()


if __name__ == "__main__":
    main()
