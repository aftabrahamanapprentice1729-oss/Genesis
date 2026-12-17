"""Targeted tests for the LOGOS planning pilot and its exported records."""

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
EXPERIMENT = ROOT / "experiments/COGNITION-0002"
sys.path[:0] = [str(ROOT), str(EXPERIMENT)]

import experiment
import world
from metrics import comparisons, outcome, summary
from telemetry import SCHEMA, observe
from src.cognition.logos import Logos, PATHS, sha, state_digest
from src.cognition.planning import (
    CountTransitions, action_sequences, choose, enumerate_trajectories, greedy, logos_step, rollout,
)


class PlanningTests(unittest.TestCase):
    def test_action_enumeration(self):
        for horizon in (1, 2, 4, 8):
            plans = list(action_sequences(horizon))
            self.assertEqual(len(plans), 2 ** (horizon + 1) - 2)
            self.assertEqual(len(set(plans)), len(plans))
            self.assertEqual(plans[:2], [(0,), (1,)])
            self.assertEqual(plans[-1], (1,) * horizon)
        for horizon in (0, 9, True):
            with self.assertRaises(ValueError):
                list(action_sequences(horizon))

    def test_deterministic_replay_and_rollout_shape(self):
        episodes = world.training_episodes(101, 12, 16)
        self.assertEqual(episodes, world.training_episodes(101, 12, 16))
        for ep in episodes:
            self.assertEqual(tuple(ep["symbols"][3:]), world.execute(tuple(ep["symbols"][:3]), ep["actions"][2:]))
        model = CountTransitions(episodes, True)
        actions = (1, 0, 0, 1)
        state = model.initial((3, 0, 1))
        result = rollout(model.step, state, actions)
        self.assertEqual(result, rollout(model.step, state, actions))
        self.assertEqual(np.asarray([prediction.scores for prediction in result.predictions]).shape, (4, 4))
        np.testing.assert_allclose([sum(prediction.scores) for prediction in result.predictions], 1)

    def test_planning_has_no_environment_access_and_oracle_does(self):
        model = CountTransitions(world.training_episodes(123, 12, 16), True)
        history = (3, 0, 1)
        with patch.object(world, "transition", side_effect=AssertionError("privileged transition")) as rule:
            candidates = tuple(enumerate_trajectories(model.step, model.initial(history), 4))
            choose(candidates, 3)
            greedy(model.step, model.initial(history), 3, 4)
            rule.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "privileged"):
                world.Oracle().candidates(history, 4)
            rule.assert_called_once()

    def test_reachability_and_paired_fixture_requirements(self):
        oracle = world.Oracle()
        scenarios = world.fixtures(82101, 3, 2)
        groups = {}
        for scenario in scenarios:
            groups.setdefault(scenario.group, []).append(scenario)
        basic_minima = []
        for queries in groups.values():
            left = queries[0]
            if left.condition == "basic":
                plans = world.answers(oracle.candidates(left.history, 8), left.goal, 8)
                basic_minima.append(len(plans[0]) if plans else None)
                if not plans:
                    self.assertNotEqual(world.execute(left.history, (0,))[-1], left.goal)
                continue
            right = queries[1]
            possible = [{p[0] for p in world.answers(oracle.candidates(q.history, 2), q.goal, 2)}
                        for q in queries]
            self.assertTrue(all(len(actions) == 1 for actions in possible))
            self.assertNotEqual(possible[0], possible[1])
            if left.condition == "switch":
                self.assertEqual(left.history, right.history)
                self.assertNotEqual(left.goal, right.goal)
            else:
                self.assertEqual(left.history[1:], right.history[1:])
                self.assertNotEqual(left.history[0], right.history[0])
                self.assertEqual(left.goal, right.goal)
                self.assertTrue(all(not world.answers(oracle.candidates(q.history, 1), q.goal, 1)
                                    for q in queries))
        self.assertEqual(basic_minima.count(None), 2)
        self.assertEqual(basic_minima.count(3), 2)
        self.assertEqual(basic_minima.count(1), 2)

    def test_metric_discrepancy_pairing_and_reachable_denominator(self):
        oracle = world.Oracle()
        plan = rollout(oracle.step, (0, 0, 0), (0, 1))
        first = plan.predictions[0].symbol
        goal = plan.predictions[1].symbol
        result = outcome(goal, plan, (first, (goal + 1) % 4), plan, (first, goal))
        self.assertEqual(result["selected_step_accuracy"], 0.5)
        self.assertEqual(result["probe_step_accuracy"], 1)
        self.assertEqual(result["score_absolute_error"], 1)
        self.assertTrue(result["prediction_discrepancy"])
        shared = dict(condition="basic", horizon=2, task_seed=7, checkpoint_sha256=None,
                      plan_length=2, candidate_count=6, search_seconds=0.01, recall_accuracy=None)
        rows = [
            dict(shared, **result, method="model", scenario_id="a", reachable=True),
            {**shared, **result, "method": "random", "scenario_id": "a", "reachable": True,
             "actual_success": True, "predicted_success": None},
            dict(shared, **result, method="model", scenario_id="b", reachable=False),
        ]
        result = next(row for row in summary(rows) if row["method"] == "model")
        self.assertEqual((result["queries"], result["reachable_failures"], result["unreachable"]), (2, 1, 1))
        [paired] = comparisons(rows, {"model": ("random",)})
        self.assertEqual(paired["delta_actual_success"], -1)
        self.assertIsNone(paired["delta_predicted_success"])

    def test_foreign_checkpoint_hash_fails_before_deserialization(self):
        config = json.loads((EXPERIMENT / "config.json").read_text())
        config["trusted_checkpoints"]["TRINITY"]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory, patch.object(Logos, "from_checkpoint") as load:
            with self.assertRaisesRegex(ValueError, "refusing to deserialize"):
                experiment.Pilot(config, Path(directory), 90).prepare()
            load.assert_not_called()

    def test_budget_preserves_completed_queries(self):
        config = json.loads((EXPERIMENT / "config.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            pilot = experiment.Pilot(config, Path(directory), 90)
            with patch.object(pilot, "run_learned", side_effect=experiment.BudgetExpired):
                pilot.run()
            decision = json.loads((pilot.output / "decision.json").read_text())
            self.assertEqual(decision["status"], "budget_exceeded")
            self.assertFalse(decision["complete"])
            self.assertEqual(decision["completed_queries"], 144)
            self.assertEqual(decision["completed_blocks"], [[82101, "controls"]])
            self.assertIn([82101, "TRINITY-S"], decision["incomplete_blocks"])
            self.assertTrue((pilot.output / "queries.csv").stat().st_size > 0)


class CheckpointTests(unittest.TestCase):
    def test_native_replay_and_frozen_switch(self):
        reference = json.loads((EXPERIMENT / "config.json").read_text())["trusted_checkpoints"]
        episodes = world.training_episodes(81001, 6, 18)
        context = (0, 0, 1)
        for name in PATHS:
            with self.subTest(name=name):
                fingerprint = sha(ROOT / PATHS[name])
                self.assertEqual(fingerprint, reference[name]["sha256"])
                engine = Logos.from_checkpoint(name).fit(episodes)
                for symbol in context:
                    engine.observe(symbol)
                before = state_digest(engine.stream.b)
                fitted = state_digest((engine.model, engine.recall_head, engine.native_heads))
                initial = engine.model.encode(engine.stream.p)
                step = logos_step(engine.model)
                candidates = tuple(enumerate_trajectories(step, initial, 4))
                self.assertEqual(len(candidates), 30)
                for goal in (0, 3):
                    plan = choose(candidates, goal).selected
                    legacy = engine.imagine(plan.actions)
                    np.testing.assert_array_equal([part.latent for part in plan.predictions],
                                                  [part["latent"] for part in legacy])
                    np.testing.assert_array_equal([part.scores for part in plan.predictions],
                                                  [part["scores"] for part in legacy])
                    self.assertEqual(np.shape([part.latent for part in plan.predictions]),
                                     (len(plan.actions), initial.size))
                self.assertEqual(state_digest(engine.stream.b), before)
                self.assertEqual(state_digest((engine.model, engine.recall_head, engine.native_heads)), fitted)
                self.assertEqual(state_digest(engine.parent), engine.parent_digest)
                engine.reset()
                events = observe(engine, context)
                self.assertEqual(state_digest(engine.stream.b), before)
                for event, symbol in zip(events, context, strict=True):
                    self.assertEqual(event["symbol"], symbol)
                    self.assertEqual(len(event["oscillators"]["chronos"]["value"]["phase_radians"]), 64)
                    spike = event["spikes"]
                    if name == "TRINITY":
                        self.assertEqual(spike["status"], "unavailable")
                    else:
                        self.assertEqual(spike["status"], "available")
                        self.assertTrue(all(0 < step["tick"] <= spike["value"]["ticks"]
                                            for step in spike["value"]["events"]))
                self.assertEqual(sha(ROOT / PATHS[name]), fingerprint)

    @unittest.skipUnless(os.environ.get("GENESIS_COGNITION_0002_RUN"), "set pilot path for export checks")
    def test_pilot_exports_match_queries(self):
        run = Path(os.environ["GENESIS_COGNITION_0002_RUN"])
        decision = json.loads((run / "decision.json").read_text())
        self.assertTrue(decision["complete"])
        self.assertTrue(all(item["unchanged"] for item in decision["checkpoints"].values()))
        with (run / "queries.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), decision["expected_queries"])
        index = {(row["scenario_id"], int(row["horizon"]), row["method"]): row for row in rows}
        self.assertEqual(len(index), len(rows))
        self.assertEqual(decision["incomplete_blocks"], [])
        self.assertTrue(decision["traces"])
        trace_groups = {}
        real_spikes = set()
        for path in decision["traces"]:
            trace = json.loads((run / path).read_text())
            self.assertEqual(trace["schema"], SCHEMA)
            scenario = trace["scenario"]
            key = scenario["group"], trace["horizon"], scenario["condition"]
            trace_groups.setdefault(key, []).append(scenario)
            self.assertEqual({r["method"] for r in trace["runs"]}, set(experiment.METHODS))
            for result in trace["runs"]:
                row = index[trace["scenario"]["id"], trace["horizon"], result["method"]]
                self.assertEqual(result["decision"]["actions"], json.loads(row["actions"]))
                self.assertEqual(result["execution"]["symbols"], json.loads(row["actual_symbols"]))
                self.assertEqual(result["search"]["candidate_count"], len(result["imagination"]["candidates"]))
                self.assertEqual(result["outcome"]["actual_success"], row["actual_success"] == "True")
                self.assertEqual(result["outcome"]["actual_success"],
                                 result["execution"]["symbols"][-1] == trace["scenario"]["goal"])
                self.assertEqual(result["outcome"]["reachable"], row["reachable"] == "True")
                self.assertEqual(result["checkpoint_fingerprint"], row["checkpoint_sha256"] or None)
                if result["architecture"]:
                    self.assertTrue(result["integrity"]["replayed_initial_state"])
                    self.assertEqual([event["symbol"] for event in result["observation"]["value"]],
                                     scenario["history"])
                    self.assertEqual([event["symbol"] for event in result["execution"]["native_states"]["value"]],
                                     result["execution"]["symbols"])
                    for event in result["observation"]["value"]:
                        spikes = event["spikes"]
                        if spikes["status"] == "available" and spikes["value"]["events"]:
                            real_spikes.add(result["architecture"])
                score = result["decision"]["score"]
                if score is not None:
                    self.assertAlmostEqual(score, float(row["predicted_goal_score"]))
                    self.assertEqual(result["outcome"]["prediction_discrepancy"],
                                     result["outcome"]["actual_success"] != result["outcome"]["predicted_success"])
        self.assertEqual(real_spikes, {"AEON", "AEON-S2-K1"})
        for (_, _, condition), scenarios in trace_groups.items():
            if condition in ("temporal", "switch"):
                self.assertEqual(len(scenarios), 2)


if __name__ == "__main__":
    unittest.main()
