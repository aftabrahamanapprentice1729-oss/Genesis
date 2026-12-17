"""GCB-1 metric, shift, isolation, trigger and export regression tests."""

import csv
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SYN=ROOT/"experiments/COGNITION-0006"
sys.path[:0]=[str(ROOT),str(SYN)]
spec=importlib.util.spec_from_file_location("gcb_runner_test",SYN/"experiment.py")
exp=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=exp
spec.loader.exec_module(exp)

from benchmarks.gcb1.suite import RawInput, memory_prediction, offline
from benchmarks.gcb1.tasks import AlgebraWorld, memory_cases
from src.cognition.synthesis import CognitiveSession, RankedMemory, posterior, trigger, uncertainty


class GCBTests(unittest.TestCase):
    def test_bounds_and_future_label_independence(self):
        case=next(memory_cases(96301,1))
        a,trace=memory_prediction(case,RawInput(),"learned",(0.,1.,0.),4,True)
        b,result=memory_prediction(replace(case,target=1-case.target,query=(case.query+1)%12),
                                   RawInput(),"learned",(0.,1.,0.),4,True)
        self.assertEqual(trace,result)
        self.assertTrue(all(len(r["after"])<=4 for r in trace))
        replay=RankedMemory(12,2,"fifo")
        replay.observe(1,2)
        fork=replay.fork()
        fork.observe(1,0)
        self.assertEqual(replay.recall(1),2)
        self.assertEqual(fork.recall(1),0)

    def test_posterior_missing_and_conflict(self):
        np.testing.assert_allclose(posterior([None]*3,[.2]*3),np.full(4,.25))
        self.assertAlmostEqual(uncertainty(posterior([None],[.2])),1.)
        conflict=posterior([0,1],[.2,.2])
        self.assertAlmostEqual(conflict[0],conflict[1])
        self.assertGreater(posterior([2,2],[.2,.2])[2],posterior([2],[.2])[2])

    def test_initiative_and_closed_session(self):
        self.assertFalse(trigger(np.ones((2,2,12)),True,2,20).requested)
        self.assertTrue(trigger(np.zeros((2,2,12)),True,2,20).requested)
        self.assertFalse(trigger(np.zeros((2,2,12)),True,0,20).requested)
        session=CognitiveSession()
        world=AlgebraWorld(2)
        session.observe(0,1)
        view=session.inspect()
        session.learn(world.rows())
        session.set_goal(world.transition(0,0,0))
        belief=np.zeros((2,12))
        belief[0,0]=1.
        self.assertEqual(session.plan(belief,3).symbols[-1],session.goal)
        self.assertEqual(session.inspect()["keys"],view["keys"])
        self.assertEqual(session.recall(0),1)
        self.assertEqual(session.replay(0,0,(0,),np.random.default_rng(2))[0],session.goal)

    def test_trial_split_and_offline_budget(self):
        cfg=json.loads(exp.DEFINITION.read_text())
        groups=[set(cfg[name]) for name in ("development_seeds","validation_seeds","evaluation_seeds")]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[i+1:]))
        sample={**cfg,"evaluation_seeds":[96301],"algebra_cases_per_seed":3}
        telemetry={"dream":[]}
        rows=list(offline(sample,telemetry))
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual(r["updates"],0 if r["variant"]=="none" else cfg["replay_updates"])
        self.assertTrue(all(len(chain)==2 for run in telemetry["dream"] for _,chain in run["synthetic_candidates"]))

    def test_metric_coverage_and_paired_units(self):
        shared=dict(category="PER",seed=1,case="x",condition="missing",method="explicit")
        base={**shared,"variant":"first","success":False,"coverage":False}
        candidate={**shared,"variant":"active","success":True,"coverage":True}
        summary=next(r for r in exp.scores([base,candidate]) if r["variant"]=="first")
        self.assertEqual(summary["n"],1)
        self.assertEqual(summary["coverage"],0.)
        self.assertIsNone(summary["accuracy_when_covered"])
        diff=next(r for r in exp.comparisons([base,candidate]) if r["variant"]=="active")
        self.assertEqual(diff["delta_success"],1)

    @unittest.skipUnless(os.environ.get("GENESIS_GCB_RUN"),"requires completed GCB-1 run")
    def test_frozen_exports_and_telemetry(self):
        root=Path(os.environ["GENESIS_GCB_RUN"])
        decision=json.loads((root/"decision.json").read_text())
        frozen=json.loads((root/"frozen_selection.json").read_text())
        self.assertTrue(decision["complete"] and decision["integrity_passed"])
        self.assertEqual(decision["frozen_definition_sha256"],exp.sha(exp.DEFINITION))
        self.assertEqual(decision["frozen_definition_sha256"],frozen["benchmark_sha256"])
        with (root/"benchmark_queries.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),decision["queries"])
        trace=json.loads((root/"telemetry.json").read_text())
        demo=trace["workbench"][0]
        self.assertEqual(demo["checkpoint"],frozen["checkpoint_sha256"][demo["architecture"]])
        self.assertEqual(sum(plan["selected"] for plan in demo["plans"]),1)
        self.assertEqual(demo["success"],demo["actual"][-1]==demo["goal"])
        row=next(r for r in rows if r["category"]=="THK" and r["case"]==demo["case"]
                 and r["method"]==demo["architecture"] and r["variant"]=="persistent_open")
        self.assertEqual(demo["success"],row["success"]=="True")
        self.assertTrue(all(len(t["calls"])<=12 for t in trace["initiative"]))


if __name__=="__main__":
    unittest.main()
