"""Targeted SOPHIA tests for modelling, isolation, integrity and exports."""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOPHIA = ROOT / "experiments/COGNITION-0003"
sys.path[:0] = [str(ROOT), str(SOPHIA)]

# Keep the two experiment drivers independently importable under test discovery.
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location("sophia_experiment", SOPHIA / "experiment.py")
sophia = module_from_spec(spec)
sys.modules[spec.name] = sophia
spec.loader.exec_module(sophia)

from models import Projection, fit_control
from protocol import Reliability, partitions, recede
from src.cognition.logos import Latent, state_digest
from src.cognition.planning import choose, enumerate_trajectories, logos_step
from src.cognition.reliability import LatentBatch, OutcomeCalibration, binary_metrics, imagine, select


class ToyTransitions:
    def scores(self, state, action):
        p = np.array([[.55, .45, 0., 0.], [.02, .08, .9, 0.]])
        return p[state[:, 0] % 2]

    def advance(self, state, symbol):
        return symbol[:, None], np.zeros(len(state), int)


def config():
    return json.loads((SOPHIA / "config.json").read_text())


class ReliabilityTests(unittest.TestCase):
    def test_batched_modal_matches_original_and_first_action_indices(self):
        rng = np.random.default_rng(1)
        p, q = rng.normal(size=(80, 8)), rng.normal(size=(80, 8))
        model = Latent(p, q, np.tile([0, 1], 40), np.repeat(np.arange(4), 20))
        state = model.encode(p[0])
        tree = imagine(LatentBatch(model), state, 4)
        candidates = tuple(enumerate_trajectories(logos_step(model), state, 4))
        np.testing.assert_allclose(np.concatenate([level.outcomes for level in tree.levels]),
                                   [item.predictions[-1].scores for item in candidates], atol=1e-13)
        for horizon in (1, 2, 4):
            for goal in range(4):
                chosen = select(tree, goal, horizon)
                previous = choose([item for item in candidates if len(item.actions) <= horizon], goal)
                self.assertEqual(chosen.actions, previous.selected.actions)

    def test_branch_retains_valid_probability_mass(self):
        tree = imagine(ToyTransitions(), [0], 4, width=2)
        self.assertTrue(all((level.retained <= 1).all() for level in tree.levels))
        self.assertTrue(all((level.uncertainty >= 0).all() for level in tree.levels))
        for level in tree.levels:
            np.testing.assert_allclose(level.outcomes.sum(axis=-1), 1.)
            self.assertTrue((level.outcomes >= 0).all())
        self.assertGreater(tree.levels[1].outcomes[0, 2], .4)
        self.assertEqual(imagine(ToyTransitions(), [0], 2).levels[1].outcomes[0, 2], 0)
        self.assertEqual(tree.state_evaluations, (2, 8, 16, 32))

    def test_calibration_metrics_and_pressure(self):
        api = OutcomeCalibration(np.array([.1, .2, .8, .9]), np.array([1, 1, 1, 1]), np.array([0, 0, 1, 1]))
        answer = api(np.array([.1, .9]), 1)
        self.assertLess(answer[0], answer[1])
        self.assertEqual(binary_metrics([0., 1.], [0., 1.])["brier"], 0.)
        self.assertAlmostEqual(binary_metrics([.5, .5], [0, 1])["nll"], np.log(2))
        self.assertEqual(binary_metrics([.5, .5], [0, 1])["ece"], 0.)
        tree = imagine(ToyTransitions(), [0], 4, width=2)
        choice = select(tree, 2, 4, api, penalty=.3, cost=2.)
        self.assertEqual(choice.length, 1)

    def test_validation_contexts_disjoint_and_reproducible(self):
        cfg = config()
        for split in cfg["task_splits"]:
            queries = sophia.world.fixtures(split["scenario_seed"], 3, 2)
            a, b = partitions(split, queries, cfg)
            self.assertEqual((a, b), partitions(split, queries, cfg))
            test_contexts = {item.history for item in queries}
            cal_contexts, tune_contexts = (set(row[0] for row in collection) for collection in (a, b))
            self.assertFalse(cal_contexts & test_contexts)
            self.assertFalse(tune_contexts & test_contexts)
            self.assertFalse(cal_contexts & tune_contexts)
            self.assertEqual(len(cal_contexts), cfg["calibration_prompts"])
            self.assertEqual(len(tune_contexts), cfg["tuning_prompts"])

    def test_reset_width_and_receding_observes_after_commit(self):
        project = Projection(np.eye(4).repeat(3, axis=0), 16)
        self.assertEqual(project.rank, 3)
        self.assertEqual(project(np.eye(4)).shape, (4, 16))
        episodes = sophia.world.training_episodes(9, 4, 27)
        fit = fit_control("history", episodes, 16, lambda: None)
        digest = sophia.fitted_digest(fit)
        api = OutcomeCalibration(np.array([.1, .2, .8, .9]), np.array([1, 1, 1, 1]), np.array([0, 0, 1, 1]))
        reliability = Reliability(1., api, api, 0., (0., 0.), (0, 0, 4), 4, 0.)
        observed = []

        def environment(history, action):
            result = sophia.world.transition(history, action)
            if observed:
                self.assertEqual(history[-1], observed[-1])
            observed.append(result)
            return result

        with patch.object(sophia.world.Oracle, "step", side_effect=AssertionError("privileged oracle")):
            result = recede(fit, reliability, (2, 0, 3), 1, 4, environment)
        self.assertEqual(result["actual"], tuple(observed))
        self.assertEqual(result["planning_calls"], len(observed))
        self.assertLessEqual(len(observed), 4)
        self.assertEqual(result["candidate_count"], sum(2 ** (h+1) - 2 for h in range(4, 4-len(observed), -1)))
        self.assertEqual(sophia.fitted_digest(fit), digest)

    def test_trusted_checkpoint_guard_and_frozen_parent(self):
        cfg = config()
        original = sophia.file_hashes(cfg)
        for name in sophia.ARCHITECTURES:
            engine = sophia.load_engine(name, cfg)
            engine.stream.observe(0)
            self.assertEqual(state_digest(engine.parent), engine.parent_digest)
        self.assertEqual(sophia.file_hashes(cfg), original)
        cfg["trusted_checkpoints"]["TRINITY"]["sha256"] = "0"*64
        with patch.object(sophia, "load") as load, self.assertRaises(ValueError):
            sophia.load_engine("TRINITY-S", cfg)
        load.assert_not_called()

    def test_deadline_writes_complete_inventory(self):
        cfg = config()
        cfg["budget_seconds"] = 1
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            sophia.Pilot(cfg, output).run()
            decision = json.loads((output / "decision.json").read_text())
            self.assertFalse(decision["complete"])
            self.assertEqual(decision["status"], "budget_exceeded")
            self.assertEqual(len(decision["incomplete_blocks"]), 10)
            self.assertTrue(decision["checkpoint_and_fitted_integrity"])
            self.assertTrue((output / "diagnostics.csv").exists())

    @unittest.skipUnless(os.environ.get("GENESIS_SOPHIA_RUN"), "set GENESIS_SOPHIA_RUN to verify pilot exports")
    def test_export_integrity_and_historical_baseline(self):
        path = Path(os.environ["GENESIS_SOPHIA_RUN"])
        decision = json.loads((path / "decision.json").read_text())
        self.assertTrue(decision["checkpoint_and_fitted_integrity"])
        with (path / "queries.csv").open() as file:
            records = list(csv.DictReader(file))
        with (sophia.PREVIOUS_RUN / "queries.csv").open() as file:
            old = {(r["scenario_id"], int(r["horizon"]), r["method"]): r for r in csv.DictReader(file)}
        baseline = [r for r in records if r["stage"] == sophia.STAGES[0] and r["variant"] == "baseline"
                    and r["method"] in (*sophia.ARCHITECTURES, "history", "current")]
        for row in baseline:
            earlier = old[row["scenario_id"], int(row["horizon"]), row["method"]]
            for field in ("actions", "actual_symbols", "actual_success", "reachable"):
                self.assertEqual(row[field], earlier[field], (field, row["method"], row["scenario_id"], row["horizon"]))
        keyed = {(r["scenario_id"], int(r["horizon"]), r["method"], r["variant"]): r for r in records
                 if r["stage"] in (sophia.STAGES[0], sophia.STAGES[2], sophia.STAGES[3])}
        self.assertEqual(len(records), decision["queries"])
        for trace in decision["traces"]:
            out = json.loads((path / trace).read_text())
            self.assertEqual(out["schema"], sophia.SCHEMA)
            for run in out["runs"]:
                row = keyed[out["scenario"], out["horizon"], run["method"], run["variant"]]
                self.assertEqual(run["execution"]["actions"], json.loads(row["actions"]))
                self.assertEqual(run["execution"]["observations"], json.loads(row["actual_symbols"]))
                self.assertEqual(run["outcome"]["actual_success"], row["actual_success"] == "True")
                for event in run["planning_calls"]:
                    self.assertEqual(sum(p["selected"] for p in event["candidates"]), 1)
                if run["checkpoint_fingerprint"]:
                    self.assertEqual(run["checkpoint_fingerprint"], row["checkpoint_sha256"])
                    self.assertEqual(run["initial_observations"]["status"], "available")


if __name__ == "__main__":
    unittest.main()
