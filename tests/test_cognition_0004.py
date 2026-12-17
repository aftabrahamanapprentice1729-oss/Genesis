"""Targeted NOESIS tests for relation learning, rollout isolation and exports."""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/COGNITION-0004"
sys.path[:0] = [str(ROOT), str(HERE)]
spec = spec_from_file_location("noesis_experiment", HERE / "experiment.py")
noesis = module_from_spec(spec)
sys.modules[spec.name] = noesis
spec.loader.exec_module(noesis)

from noesis_world import (
    OBJECTS, OBJECT, ERASED, Workbench, event, experiences, fixtures, payload, perturb, prompt, validation_examples,
)
from sensors import ARCHITECTURES, Decoder, NativeEncoder, load_engine, protected
from src.cognition.composition import TransitionModel, condition, fixed_rollout, imagine, initial_belief, select
from src.cognition.logos import state_digest


def config():
    return json.loads((HERE / "config.json").read_text())


class NoesisTests(unittest.TestCase):
    def test_generation_and_composition_split(self):
        for seeds in config()["task_splits"]:
            left = noesis.prepare(seeds, 3)
            right = noesis.prepare(seeds, 3)
            np.testing.assert_array_equal(left.world.routes, right.world.routes)
            self.assertEqual(left.episodes, right.episodes)
            self.assertEqual(left.tests, right.tests)
            prior = {(e.mode, e.source, e.actions) for e in left.episodes}
            self.assertEqual(len(left.rows), 72)
            self.assertEqual(len(set(left.rows[:48])), 48)
            self.assertEqual(set.union(*(set(r) for r in left.world.roots.values())), set(range(OBJECTS)))
            self.assertEqual(sum(len(r) for r in left.world.roots.values()), OBJECTS)
            self.assertTrue(all(source in left.world.roots["validation"] for _, source, _, _ in
                                validation_examples(left.world, seeds["validation_seed"], 12)))
            for q in (*left.tests, *left.dream_tests):
                root_split = "dream" if q.phase == "dream" else "test"
                self.assertIn(q.source, left.world.roots[root_split])
                self.assertTrue(all((q.mode, q.source, actions) not in prior for actions in q.solutions))
                if q.composition == "familiar":
                    self.assertTrue(all(len(set(a)) == 1 for a in q.solutions))
                if q.composition == "unseen-2":
                    self.assertTrue(all(len(set(a)) == 2 for a in q.solutions))

    def test_memory_and_switch_counterfactuals(self):
        world = Workbench(94001)
        scenarios = fixtures(world, 94201, "test", 3)
        pairs = {}
        for q in scenarios:
            if q.phase in ("memory", "switch"):
                pairs.setdefault(q.group, []).append(q)
        self.assertEqual({q.delay for q in scenarios if q.phase == "memory"}, {2, 4, 8, 16})
        for a, b in pairs.values():
            h1, h2 = (prompt(q.mode, q.source, q.delay) for q in (a, b))
            self.assertEqual(len(h1), a.delay+2)
            self.assertEqual(h1[1:], h2[1:])
            self.assertTrue({p[0] for p in a.solutions}.isdisjoint(p[0] for p in b.solutions))
            self.assertTrue(all(world.run(q.mode, q.source, acts)[-1] == q.goal
                                for q in (a, b) for acts in q.solutions))
            if a.phase == "memory":
                self.assertNotEqual(h1[0], h2[0])
                self.assertEqual(a.goal, b.goal)
            else:
                self.assertEqual(h1, h2)
                self.assertNotEqual(a.goal, b.goal)
        erased = perturb(prompt(1, 8, 8), "missing", np.random.default_rng(0))
        self.assertEqual(erased[0][0], ERASED)
        scores, objects = Decoder(None).decode(erased)
        np.testing.assert_array_equal(scores, [.5, .5])
        self.assertEqual(objects.argmax(), 8)

    def test_relationship_execution_and_isolated_learned_imagination(self):
        world = Workbench(94001)
        episodes = experiences(world, 94101)
        rows = [row for ep in episodes for row in ep.rows()]
        q = next(q for q in fixtures(world, 94201, "test", 3) if q.composition == "unseen-3")
        belief = initial_belief(np.eye(2)[q.mode], np.eye(OBJECTS)[q.source])
        expect = world.run(q.mode, q.source, q.solutions[0])
        with patch.object(world, "transition", side_effect=AssertionError("privileged simulator")) as rule:
            model = TransitionModel(rows, OBJECTS, "graph")
            future = fixed_rollout(model, belief, q.solutions[0])
            self.assertEqual(future.symbols, expect)
            tree = imagine(model, belief, q.depth)
            self.assertEqual(len(tree), 14)
            self.assertEqual(select(tree, q.goal).symbols[-1], q.goal)
            self.assertTrue(all(np.allclose(p.sum(), 1.) for item in tree for p in item.distributions))
            rule.assert_not_called()

    def test_frozen_switch_and_actual_feedback(self):
        split = noesis.prepare(config()["task_splits"][0], 3)
        model = TransitionModel(split.rows, OBJECTS, "graph")
        decoder = Decoder(None)
        a = next(q for q in split.tests if q.phase == "switch")
        b = next(q for q in split.tests if q.group == a.group and q is not a)
        belief = initial_belief(*decoder.decode(prompt(a.mode, a.source, a.delay)))
        digest = state_digest(model)
        tree = imagine(model, belief, a.depth)
        self.assertNotEqual(select(tree, a.goal).actions[0], select(tree, b.goal).actions[0])
        current = a.source
        witness = []

        def observer(action):
            nonlocal current
            current = split.world.transition(a.mode, current, action)
            witness.append(current)
            return event(OBJECT, current)

        acts, forecasts, actual, calls, considered, _, _ = noesis.adaptive(
            model, belief, decoder, a.goal, a.depth, observer, True)
        self.assertEqual(tuple(witness), actual)
        self.assertEqual(actual[-1], a.goal)
        self.assertEqual(len(calls), len(acts))
        self.assertGreater(considered, 0)
        self.assertEqual(len(forecasts), len(actual))
        self.assertEqual(state_digest(model), digest)
        np.testing.assert_allclose(condition(belief, np.eye(OBJECTS)[10]).sum(), 1)

    def test_checkpoint_pinning_and_association_fork(self):
        cfg = config()
        for candidate in ARCHITECTURES:
            engine = load_engine(candidate, cfg)
            baseline = protected(engine)
            enc = NativeEncoder(engine)
            events = prompt(0, 0, 2)
            on = enc.features_at(events)
            off = enc.features_at(events, association=False)
            for variant in (on, off):
                self.assertTrue(np.isfinite(variant["native"]).all())
                self.assertEqual(variant["chronos"].size, 128)
            self.assertEqual(protected(engine), baseline)
            self.assertEqual(state_digest(engine.parent), engine.parent_digest)
        cfg["trusted_checkpoints"]["TRINITY"]["sha256"] = "0"*64
        with patch("sensors.load") as load, self.assertRaises(ValueError):
            load_engine("TRINITY-S", cfg)
        load.assert_not_called()

    def test_deadline_and_no_fabricated_dream_file(self):
        cfg = config()
        cfg["budget_seconds"] = 1
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            noesis.Pilot(cfg, output).run()
            decision = json.loads((output / "decision.json").read_text())
            self.assertEqual(decision["status"], "budget_exceeded")
            self.assertEqual(len(decision["incomplete_blocks"]), 9)
            self.assertFalse((output / "dream_learning.csv").exists())

    @unittest.skipUnless(os.environ.get("GENESIS_NOESIS_RUN"), "set GENESIS_NOESIS_RUN for trace checks")
    def test_outcome_trace_metrics_and_replay_match_records(self):
        path = Path(os.environ["GENESIS_NOESIS_RUN"])
        decision = json.loads((path / "decision.json").read_text())
        self.assertTrue(decision["complete"])
        self.assertTrue(decision["checkpoint_and_parameter_integrity"])
        with (path / "queries.csv").open() as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), decision["queries"])
        key_fields = ("scenario_id", "stage", "condition", "method", "variant", "policy")
        index = {tuple(r[k] for k in key_fields): r for r in records if r["stage"] != "sample"}
        for file in decision["traces"]:
            trace = json.loads((path / file).read_text())
            self.assertEqual(trace["schema"], noesis.SCHEMA)
            self.assertFalse(trace["full_composition_seen_in_training"])
            for run in trace["runs"]:
                row = index[trace["scenario_id"], trace["stage"], trace["condition"], run["method"],
                            run["variant"], run["policy"]]
                self.assertEqual(run["executed_actions"], json.loads(row["actions"]))
                self.assertEqual(run["actual_objects"], json.loads(row["actual"]))
                self.assertEqual(run["success"], row["actual_success"] == "True")
                self.assertEqual(run["success"], run["actual_objects"][-1] == trace["goal"])
                self.assertEqual(run["checkpoint_sha256"], row["checkpoint_sha256"] or None)
                if run["checkpoint_sha256"]:
                    native = run["native"]
                    self.assertEqual(native["status"], "available")
                    measured = trace["native_observations"][native["prompt_ref"]]
                    self.assertEqual([event["event_tokens"] for event in measured["temporal_prompt"]],
                                     trace["observed_prompt"])
                    self.assertEqual(measured["initial_object_readout"][0]["event_tokens"],
                                     trace["observed_prompt"][-1])
                    feedback = native["feedback_one_event_reads"]
                    self.assertEqual(len(feedback), len(run["actual_objects"]) if run["policy"] == "receding" else 0)
                self.assertTrue(all(sum(c["selected"] for c in call["candidates"]) == 1
                                    for call in run["planning_calls"]))
        with (path / "generalization.csv").open() as stream:
            summaries = list(csv.DictReader(stream))
        for row in summaries:
            self.assertAlmostEqual(float(row["actual_success"]), int(row["successes"])/int(row["queries"]))
        offline = json.loads((path / "offline_experience.json").read_text())
        for family in offline:
            for arm, rows in family["added_transitions"].items():
                self.assertEqual(len(rows), 0 if arm == "no_offline" else 24)


if __name__ == "__main__":
    unittest.main()
