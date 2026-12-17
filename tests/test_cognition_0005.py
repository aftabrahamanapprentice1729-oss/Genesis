"""MNEMOSYNE bounded-memory, held-out and requirement tests."""

import csv
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/COGNITION-0005"
sys.path[:0] = [str(ROOT), str(HERE)]
spec = spec_from_file_location("mnemosyne_experiment", HERE / "experiment.py")
exp = module_from_spec(spec)
sys.modules[spec.name] = exp
spec.loader.exec_module(exp)

from memory_protocol import EventMemory, binding_trials, run_binding
from noesis_world import CUE, INTERVENING, OBJECT, event, prompt
from sensors import Decoder, NativeEncoder, load_engine, protected
from src.cognition.working_memory import AssociativeStore, PersistentState


def config():
    return json.loads((HERE / "config.json").read_text())


class MemoryTests(unittest.TestCase):
    def test_bounded_state_and_imagination_fork(self):
        state = PersistentState(2)
        self.assertIsNone(state.retrieve())
        state.update([1., -2.], 1.)
        state.update([0., 1.], 0.)
        np.testing.assert_array_equal(state.retrieve(), [1., -1.])
        imaginary = state.fork()
        imaginary.update([-1., 1.], .5)
        np.testing.assert_array_equal(imaginary.retrieve(), [0., 0.])
        np.testing.assert_array_equal(state.retrieve(), [1., -1.])
        self.assertEqual(state.writes, 1)
        with self.assertRaises(ValueError):
            state.update([0., 1.], 1.1)

    def test_content_retrieval_eviction_and_fork(self):
        store = AssociativeStore(2, 3, 1)
        a, b, c = np.eye(3)
        store.write(a, [.25])
        store.write(b, [.75])
        np.testing.assert_array_equal(store.retrieve(b).value, [.75])
        store.write(a, [.5])
        copy = store.fork()
        copy.write(c, [1.])
        self.assertIsNone(copy.retrieve(b).value)
        np.testing.assert_array_equal(store.retrieve(b).value, [.75])
        np.testing.assert_array_equal(copy.retrieve(a).value, [.5])
        self.assertEqual(len(copy.order), 2)

    def test_gating_and_future_labels(self):
        model = EventMemory(None, Decoder(None), .97)
        model.gate_validation()
        for target in (0, 1):
            tokens = (event(CUE, target), *(event(INTERVENING, i) for i in range(8, 16)), event(OBJECT, 11))
            p, state, trace = model.replay(tokens, "persistent", trace=True)
            self.assertEqual(int(p.argmax()), target)
            self.assertEqual(state.writes, 1)
            self.assertTrue(all(row["gate"] == 0 for row in trace[1:]))
            self.assertTrue(all(row["memory_before"] == row["memory_after"] for row in trace[1:]))
        trial = next(t for t in binding_trials(95201, (8,)) if t.condition == "clean")
        result = run_binding(model, trial, "associative")
        counterfactual = run_binding(model, replace(trial, target=1-trial.target, address=-1), "associative")
        self.assertEqual(result["prediction"], counterfactual["prediction"])
        self.assertEqual(result["retrieved_address"], counterfactual["retrieved_address"])
        self.assertEqual(result["retained_slots"], 8)
        self.assertTrue(result["item_correct"])
        self.assertNotEqual(result["recall_correct"], counterfactual["recall_correct"])

    def test_frozen_checkpoint_and_memory_gate(self):
        cfg = config()
        for name in exp.ARCHITECTURES:
            brain = load_engine(name, cfg)
            before = protected(brain)
            encoder = NativeEncoder(brain)
            original = Decoder(encoder).fit(lambda: None)
            memory = EventMemory(encoder, original, .97)
            memory.gate_validation()
            learned = exp.state_digest(memory.weights())
            values = [memory.replay(prompt(i, 3, 2), "persistent")[0] for i in range(2)]
            self.assertEqual([int(p.argmax()) for p in values], [0, 1])
            self.assertEqual(exp.state_digest(memory.weights()), learned)
            self.assertEqual(exp.state_digest(brain.parent), brain.parent_digest)
            self.assertEqual(protected(brain), before)

    def test_heldout_splits_and_deadline(self):
        cfg = config()
        cfg["budget_seconds"] = 1
        with tempfile.TemporaryDirectory() as temp:
            pilot = exp.Pilot(cfg, Path(temp))
            pilot.run()
            decision = json.loads((pilot.output / "decision.json").read_text())
            self.assertEqual(decision["status"], "budget_exceeded")
            self.assertFalse((pilot.output / "retrieval.csv").exists())
        historical = {s["world_seed"] for s in cfg["task_splits"]}
        fresh = {s["world_seed"] for s in cfg["fresh_splits"]}
        self.assertFalse(historical & fresh)
        for settings in cfg["fresh_splits"]:
            split = exp.noesis.prepare(settings, 3)
            roots = split.world.roots
            self.assertFalse(set(roots["test"]) & set(roots["training"]))
            self.assertTrue(all(q.source in roots["test"] for q in split.tests))

    @unittest.skipUnless(os.environ.get("GENESIS_MNEMOSYNE_RUN"), "set pilot directory for telemetry checks")
    def test_final_exports_replay_and_thresholds(self):
        directory = Path(os.environ["GENESIS_MNEMOSYNE_RUN"])
        decision = json.loads((directory / "decision.json").read_text())
        self.assertTrue(decision["integrity"])
        self.assertTrue(decision["complete"])
        self.assertTrue(decision["passing_hybrid_candidates"])
        with (directory / "queries.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(decision["query_count"], len(rows))
        with (directory / "historical_verification.csv").open() as stream:
            self.assertTrue(all(row["matches"] == "True" for row in csv.DictReader(stream)))
        exported = []
        for filename in ("retrieval.csv", "interference.csv"):
            with (directory / filename).open() as stream:
                exported.extend(csv.DictReader(stream))
        for file in decision["traces"]:
            trace = json.loads((directory / file).read_text())
            self.assertEqual(trace["schema"], exp.SCHEMA)
            if "runs" not in trace:
                self.assertIn("binding_runs", trace)
                for run in trace["binding_runs"]:
                    match = next(r for r in exported if r["candidate"] == run["architecture"]
                                 and r["arm"] == "associative" and r["load"] == str(trace["load"])
                                 and r["condition"] == trace["condition"] and r["seed"] == str(trace["seed"])
                                 and r["trial"] == str(trace["trial"]))
                    self.assertEqual(run["result"]["prediction"], int(match["prediction"]))
                    self.assertEqual(run["result"]["item_correct"], match["item_correct"] == "True")
                    self.assertTrue(run["result"]["similarity_scores"])
                continue
            for run in trace["runs"]:
                stage = "composition" if trace["condition"] == "clean" else "robustness"
                row = next(r for r in rows if r["scenario_id"] == trace["scenario_id"] and r["stage"] == stage
                           and r["method"] == run["architecture"] and r["condition"] == trace["condition"]
                           and r["memory_arm"] == run["arm"])
                self.assertEqual(run["selected_actions"], json.loads(row["actions"]))
                self.assertEqual(run["success"], row["actual_success"] == "True")
                self.assertEqual(run["success"], run["actual"][-1] == trace["goal"])
                if run["arm"] == "persistent":
                    updates = run["memory"]["updates"]
                    self.assertEqual([x["observation"] for x in updates], trace["observations"])
                    for before, after in zip(updates, updates[1:]):
                        self.assertEqual(before["memory_after"], after["memory_before"])


if __name__ == "__main__":
    unittest.main()
