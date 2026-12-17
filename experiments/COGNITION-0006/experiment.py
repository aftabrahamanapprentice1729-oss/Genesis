#!/usr/bin/env python3
"""SYNTHESIS confirmatory benchmark runner."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import resource
from statistics import mean
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

from reference import HERE, ROOT, csvrows, module, read
sys.path.insert(0,str(ROOT))
from benchmarks.gcb1 import suite
from benchmarks.gcb1.tasks import AlgebraWorld
from src.checkpointing import load
from src.cognition.composition import TransitionModel, fixed_rollout
from src.cognition.logos import Logos, PATHS, sha, state_digest

MN=ROOT/"experiments/COGNITION-0005"
DEFINITION=ROOT/"benchmarks/gcb1/definition.json"
OUTPUT_NAMES={"MEM":"memory","PER":"perception","IMG":"imagination","THK":"thinking","DRM":"dream_learning",
              "INI":"cognitive_initiative","LRN":"adaptation","EFF":"efficiency"}


class Deadline(Exception):
    pass


def average(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return mean(values) if values else None


def grouped(records,keys):
    result=defaultdict(list)
    for row in records:
        result[tuple(row.get(k) for k in keys)].append(row)
    return result


def scores(records):
    fields=("category","method","variant","condition","budget")
    for key,values in sorted(grouped(records,fields).items(),key=lambda item:str(item[0])):
        answered=[v for v in values if v.get("coverage") is True]
        result={**dict(zip(fields,key)),"n":len(values),"successes":sum(v["success"] is True for v in values),
                "accuracy":average(values,"success"),"coverage":average(values,"coverage"),
                "accuracy_when_covered":average(answered,"success"),
                "task_splits":len({r["seed"] for r in values})}
        for name in ("brier","nll","step_accuracy","first_correct","prediction_disagreement","seconds","fit_seconds",
                     "calls","updates","evidence_reads","candidates","feedback","simulated_evaluations","parameters",
                     "memory_bytes","checkpoint_bytes","generated_candidates"):
            result[name]=average(values,name)
        probability=[r for r in values if r.get("confidence") is not None]
        result["ece"]=sum(len(bucket)/len(probability)*abs(average(bucket,"confidence")-average(bucket,"success"))
                          for bucket in grouped([{**r,"bin":min(9,int(10*r["confidence"]))} for r in probability],
                                                ("bin",)).values()) if probability else None
        result["split_accuracy"]={str(seed[0]):average(block,"success") for seed,block in grouped(values,("seed",)).items()}
        yield result


def comparisons(records):
    keys=("category","seed","case","condition","budget")
    references={
        "MEM": lambda r:(("explicit","fifo"),(r["method"],"fifo")),
        "PER": lambda r:(("explicit","active"),(r["method"],"first")),
        "IMG": lambda r:(("relational","persistent"),("graph","full")),
        "THK": lambda r:(("relational","persistent_open"),(r["method"],"native_open")),
        "DRM": lambda r:((r["method"],"real_replay"),(r["method"],"extra_real")),
        "INI": lambda r:(("graph","periodic"),("graph","random")),
        "LRN": lambda r:((r["method"],"recent"),(r["method"],"frozen")),
    }
    for k,values in grouped(records,keys).items():
        index={(r["method"],r["variant"]):r for r in values}
        compare=references.get(k[0])
        if compare is None:
            continue
        for row in values:
            for name,variant in dict.fromkeys(compare(row)):
                base=index.get((name,variant))
                if base is None or base is row:
                    continue
                yield {**dict(zip(keys,k)),"method":row["method"],"variant":row["variant"],"baseline":name,
                       "baseline_variant":variant,"delta_success":int(row["success"])-int(base["success"]),
                       "success":row["success"],"baseline_success":base["success"]}


class Runner:
    def __init__(self,cfg,out,reference,manifest=None):
        self.cfg,self.out,self.reference=cfg,out,reference
        self.manifest=manifest
        self.start=perf_counter()
        self.rows,self.done=[],[]
        self.trace={"schema":"genesis.gcb1/1","memory":{},"perception":{},"dream":[],"initiative":[],"workbench":[]}
        self.fits,self.before={},{}
        self.scope=None

    def tick(self):
        if perf_counter()-self.start>=self.cfg["budget_seconds"]-3:
            raise Deadline

    def write_json(self,name,value):
        file=self.out/name
        tmp=file.with_suffix(".tmp")
        tmp.write_text(json.dumps(value,allow_nan=False,indent=2)+"\n")
        tmp.replace(file)

    def write_csv(self,name,rows):
        if not rows:
            return
        fields=list(dict.fromkeys(k for r in rows for k in r))
        file=self.out/name
        tmp=file.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(tuple,list,dict)) else v for k,v in r.items()} for r in rows)
        tmp.replace(file)

    def setup(self):
        mn=module("gcb_mnemosyne",MN/"experiment.py")
        self.mn=mn
        config=read(MN/"config.json")
        self.legacy=mn.Pilot(config,self.out)
        if self.manifest is None:
            path={name:(ROOT/PATHS[inner],config["trusted_checkpoints"][inner]["sha256"],
                        config["trusted_checkpoints"][inner]["brain_seed"])
                  for name,inner in mn.ARCHITECTURES.items()}
        else:
            path={name:(Path(self.manifest[name]["path"]),self.manifest[name]["sha256"],
                        self.manifest[name]["brain_seed"]) for name in mn.ARCHITECTURES}
        self.path=path
        for name,(file,expected,seed) in path.items():
            self.tick()
            contents=file.read_bytes()
            if sha256(contents).hexdigest()!=expected:
                raise ValueError(f"Checkpoint fingerprint mismatch for {name}")
            brain=Logos(mn.ARCHITECTURES[name],load(io.BytesIO(contents),trusted=True),config["sensory_permutation_seed"])
            if getattr(brain.parent,"seed",seed)!=seed:
                raise ValueError(f"Checkpoint seed differs for {name}")
            brain.checkpoint_sha=expected
            self.legacy.engines[name]=brain
            self.legacy.encoders[name]=mn.noesis.NativeEncoder(brain)
            self.legacy.core_baselines[name]=mn.protected(brain)
            self.legacy.config["trusted_checkpoints"][brain.name]["brain_seed"]=seed
            self.before[name]=expected
        self.legacy.encoders["reservoir"]=mn.noesis.Reservoir()
        self.legacy.memory_learning()
        self.frontends={"explicit":suite.RawInput()}
        for name,encoder in self.legacy.encoders.items():
            self.tick()
            start=perf_counter()
            self.frontends[name]=suite.EncodedInput(encoder)
            path_entry=path.get(name)
            self.rows.append(suite.record("EFF",0,name,name,"frontend","fit",None,
                                         fit_seconds=perf_counter()-start,parameters=self.frontends[name].parameters,
                                         checkpoint_bytes=path_entry[0].stat().st_size if path_entry else None))
        parameters={}
        for name,value in self.legacy.memory_models.items():
            parameters[name]={"memory_bytes":8*value.width,"memory_fit_seconds":self.legacy.memory_seconds[name],
                              "gate_weights":value.gates[value.gate_style].weights.size,"recall_weights":value.readout.weights.size}
            self.rows.append(suite.record("EFF",0,name,name,"persistent","fit",None,**parameters[name]))
        self.weights,self.validation,self.memory_selected=suite.fit_memory(self.cfg,self.frontends)
        self.channels=suite.channel_fit(self.cfg)
        self.write_json("frozen_selection.json",{"benchmark_sha256":sha(DEFINITION),
                        "checkpoint_sha256":self.before,"brain_seeds":{n:p[2] for n,p in path.items()},
                        "memory_weights":self.weights,"validation_accuracy":self.validation,
                        "selected_memory_policy":self.memory_selected,"channel_calibration":self.channels,
                        "parameters":parameters})

    def consume(self,producer):
        for row in producer:
            self.tick()
            self.rows.append(row)

    def workbench(self):
        self.legacy.partition="fresh"
        for seed in self.cfg["workbenches"]:
            self.tick()
            split=self.mn.noesis.prepare(seed,3)
            for q in split.tests:
                for name in (*self.mn.ARCHITECTURES,"history","relational","reservoir","current","random","oracle"):
                    arms=("full","persistent") if name in self.legacy.memory_models and name!="history" else ("full",)
                    for arm in arms:
                        self.tick()
                        self.legacy.arm=arm
                        row=self.legacy.solve(split,q,name,"composition",inference=q.phase=="test")
                        self.legacy.arm="full"
                        variant="persistent" if arm=="persistent" or name in ("history","relational") else "native"
                        self.rows.append(suite.record("THK",split.seed,q.id,name,variant+"_open",q.composition,
                                          row["actual_success"],prediction_disagreement=row["disagreement"],
                                          candidates=row["candidates"],seconds=row["search_seconds"],
                                          feedback=0,first_action=row["actions"][0],group=q.group,
                                          policy="open",observation_mode="clean"))
                        if q.phase=="test":
                            for item in self.legacy.inference[-3:]:
                                if item["endpoint_correct"] is not None:
                                    self.rows.append(suite.record("IMG",split.seed,q.id+":"+str(item["probe"]),name,
                                            variant,"one_step" if item["direct_retrieval"] else "counterfactual",
                                            item["endpoint_correct"],step_accuracy=item["step_accuracy"]))
                        if name in self.mn.ARCHITECTURES or name in ("history","relational","reservoir"):
                            self.legacy.arm=arm
                            rec=self.legacy.solve(split,q,name,"planning",policy="receding")
                            self.legacy.arm="full"
                            self.rows.append(suite.record("THK",split.seed,q.id,name,variant+"_receding",q.composition,
                                              rec["actual_success"],prediction_disagreement=rec["disagreement"],
                                              candidates=rec["candidates"],seconds=rec["search_seconds"],
                                              feedback=rec["feedback_observations"],first_action=rec["actions"][0],group=q.group,
                                              policy="receding",observation_mode="clean"))
                        if (name=="AEON" and q.composition=="unseen-4" and arm=="persistent"
                                and not self.trace["workbench"]):
                            self.legacy.arm=arm
                            _,tokens,picked,tree,_=self.legacy.solve(split,q,name,"composition",tracing=True)
                            self.legacy.arm="full"
                            self.trace["workbench"].append({
                                "case":q.id,"architecture":name,"checkpoint":self.before[name],"goal":q.goal,
                                "native_observations":self.mn.noesis.capture_events(self.legacy.encoders[name],tokens),
                                "plans":[self.legacy.pack_future(f,picked,q.goal,None) for f in tree],
                                "actual":row["actual"],"success":row["actual_success"]})
        for seed in self.cfg["evaluation_seeds"]:
            world=AlgebraWorld(seed)
            for family in ("ridge","graph"):
                for n in (24,48):
                    fitted=TransitionModel(world.rows()[:n],12,family)
                    self.consume(suite.imagination_records("IMG",seed,world,fitted,family,
                                                            "full" if n==48 else "budget24",
                                                            self.cfg["algebra_cases_per_seed"],"algebra_depth4"))

    def finish(self,status,error,missing):
        all_scores=list(scores(self.rows))
        self.write_csv("benchmark_scores.csv",all_scores)
        self.write_csv("summary.csv",all_scores)
        self.write_csv("benchmark_queries.csv",self.rows)
        self.write_csv("paired_comparisons.csv",list(comparisons(self.rows)))
        for code,name in OUTPUT_NAMES.items():
            self.write_csv(name+".csv",[r for r in self.rows if r["category"]==code])
        ablations=[r for r in all_scores if r["variant"] in ("fifo","novelty","periodic","learned","native_open",
                                                             "persistent_open","first","active")]
        self.write_csv("ablations.csv",ablations)
        hist=self.improvements(all_scores)
        self.write_csv("improvement_history.csv",list(hist))
        integrity={}
        if hasattr(self,"legacy"):
            for name,brain in self.legacy.engines.items():
                integrity[name]={
                    "before":self.before.get(name),"after":sha(self.path[name][0]),
                    "parent_unchanged":state_digest(brain.parent)==brain.parent_digest,
                    "protected_unchanged":self.mn.protected(brain)==self.legacy.core_baselines[name],
                    "memory_readouts_unchanged":state_digest(self.legacy.memory_models[name].weights())==
                                                self.legacy.memory_digests[name] if name in self.legacy.memory_models else None,
                }
        intact=all(r["before"]==r["after"] and r["parent_unchanged"] and r["protected_unchanged"] and
                   r["memory_readouts_unchanged"] is not False for r in integrity.values())
        # Publish observations per individual; do not expand two data seeds into brains.
        if hasattr(self,"path"):
            reps=[]
            for name,p in self.path.items():
                for row in all_scores:
                    if row["method"]==name:
                        reps.append({"brain_seed":p[2],"checkpoint_sha256":p[1],
                                     "independent_individuals_for_architecture":1,**row})
            self.write_csv("replication.csv",reps)
        self.trace["checkpoint_integrity"]=integrity
        if self.before:
            self.write_json("telemetry.json",self.trace)
        if not intact:
            status,error="failed_integrity",error
        self.write_json("decision.json",{"status":status,"complete":status=="completed","error":error,
                        "completed_stages":self.done,"incomplete_stages":missing,"queries":len(self.rows),
                        "elapsed_seconds":perf_counter()-self.start,"budget_seconds":self.cfg["budget_seconds"],
                        "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "integrity_passed":intact,"milestones":self.milestones(),"mathematical_profile":"GCB-1",
                        "independent_brains_per_architecture":1,
                        "reference":str(self.reference),"frozen_definition_sha256":sha(DEFINITION)})

    def rate(self,category,method,variant,conditions,budget=None):
        rows=[r for r in self.rows if r["category"]==category and r["method"]==method and r["variant"]==variant
              and r["condition"] in conditions and (budget is None or r.get("budget")==budget)]
        return average(rows,"success")

    def milestones(self):
        def entry(value,key):
            limit=self.cfg["acceptance"][key]
            return {"value":value,"threshold":limit,"met":value>=limit if value is not None else None}
        def diff(a,b):
            return a-b if a is not None and b is not None else None
        selected=getattr(self,"memory_selected","learned")
        return {
            "MEM":entry(self.rate("MEM","explicit",selected,("repeat","uniform")),"memory_min"),
            "PER":entry(self.rate("PER","explicit","active",("medium",)),"perception_medium_min"),
            "IMG":entry(self.rate("IMG","AEON","persistent",("counterfactual",)),"imagination_endpoint_min"),
            "THK":entry(self.rate("THK","AEON","persistent_open",("unseen-2","unseen-3","unseen-4")),"thinking_unseen_min"),
            "DRM":entry(diff(self.rate("DRM","graph","filtered",("planning",)),
                             self.rate("DRM","graph","real_replay",("planning",))),"dream_gain_over_real_replay"),
            "INI":entry(diff(self.rate("INI","graph","internal",("depth4",)),
                             self.rate("INI","graph","periodic",("depth4",))),"initiative_gain_over_periodic"),
            "LRN_new":entry(self.rate("LRN","graph","context_bank",("changed",),24),"adaptation_new_min"),
            "LRN_old":entry(self.rate("LRN","graph","context_bank",("old",),24),"adaptation_old_min"),
        }

    def improvements(self,summarized):
        specs=[
            ("MEM","explicit","learned","fifo","repeat","recurrence-conditioned priority"),
            ("MEM","explicit","learned","fifo","uniform","same priority under uniform queries"),
            ("PER","explicit","active","first","medium","confidence-gated repeated sensing"),
            ("PER","AEON","active","first","missing","missing-information control"),
            ("THK","AEON","persistent_open","native_open","unseen-4","bounded marked state"),
            ("DRM","graph","generated","real_replay","planning","unfiltered counterfactual replay"),
            ("DRM","graph","filtered","real_replay","planning","confidence-filtered replay"),
            ("INI","graph","internal","periodic","depth4","support-triggered exploratory objective"),
            ("INI","graph","internal","external","depth4","state trigger versus same model-guided selection"),
        ]
        for cat,method,variant,baseline,condition,hypothesis in specs:
            a=self.rate(cat,method,variant,[condition])
            b=self.rate(cat,method,baseline,[condition])
            if a is not None and b is not None:
                yield {"category":cat,"method":method,"variant":variant,"baseline":baseline,"condition":condition,
                       "hypothesis":hypothesis,"accuracy":a,"baseline_accuracy":b,"difference":a-b,
                       "result":"improved" if a>b else "matched" if a==b else "degraded"}

    def run(self):
        stages=[
            ("freeze",self.setup),("memory",lambda:self.consume(suite.memory(self.cfg,self.frontends,self.weights,self.trace))),
            ("perception",lambda:self.consume(suite.perception(self.cfg,self.frontends,self.channels,self.trace))),
            ("imagination_thinking",self.workbench),("dream",lambda:self.consume(suite.offline(self.cfg,self.trace))),
            ("initiative",lambda:self.consume(suite.initiative(self.cfg,self.trace))),
            ("adaptation",lambda:self.consume(suite.adaptation(self.cfg))),
        ]
        status,error="completed",None
        try:
            self.write_json("config.json",self.cfg)
            for name,step in stages:
                self.tick()
                step()
                self.done.append(name)
                self.write_json("stage_progress.json",{"completed":self.done,"queries":len(self.rows)})
                self.write_csv("checkpoint_queries.csv",self.rows)
                print(name,"completed",len(self.rows),f"{perf_counter()-self.start:.2f}s",flush=True)
        except Deadline:
            status="budget_exceeded"
        except Exception as exc:
            status,error="error",f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.finish(status,error,[name for name,_ in stages if name not in self.done])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=HERE/"results/frozen-reference-v1")
    parser.add_argument("--checkpoint-manifest",type=Path)
    parser.add_argument("--budget-seconds",type=float)
    args=parser.parse_args()
    if not (args.reference/"frozen_reference.csv").exists():
        parser.error("Run reference.py before confirmatory evaluation")
    cfg=read(DEFINITION)
    if args.budget_seconds is not None:
        if not np.isfinite(args.budget_seconds) or args.budget_seconds<=0:
            parser.error("Budget must be positive and finite")
        cfg["budget_seconds"]=args.budget_seconds
    manifest=read(args.checkpoint_manifest) if args.checkpoint_manifest else None
    if manifest is not None and (set(manifest)!={"TRINITY-S","AEON","AEON-S2-K1"} or any(
            not row.get("path") or not row.get("sha256") or not Path(row["path"]).is_file()
            for row in manifest.values())):
        parser.error("Supply a complete, locally trusted cohort with existing paths and pinned hashes")
    output=HERE/"results"/datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(exist_ok=False)
    print(f"Writing {output.relative_to(ROOT)}",flush=True)
    Runner(cfg,output,args.reference,manifest).run()


if __name__=="__main__":
    main()
