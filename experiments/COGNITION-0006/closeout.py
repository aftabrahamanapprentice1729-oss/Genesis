"""Derive reporting tables from immutable completed GCB-1 query records."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from experiment import Runner
from reference import csvrows, read
from benchmarks.gcb1.tasks import memory_cases

CANDIDATES=("TRINITY-S","AEON","AEON-S2-K1")


def write(path,rows):
    rows=list(rows)
    if not rows:
        return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def portions(rows,name):
    choices={
        "memory_learned_repeat":("MEM","learned",("repeat",)),
        "memory_learned_uniform":("MEM","learned",("uniform",)),
        "perception_active_medium":("PER","active",("medium",)),
        "imagination_native":("IMG","native",("counterfactual",)),
        "imagination_persistent":("IMG","persistent",("counterfactual",)),
        "thinking_native":("THK","native_open",("unseen-2","unseen-3","unseen-4")),
        "thinking_native_receding":("THK","native_receding",("unseen-2","unseen-3","unseen-4")),
        "thinking_persistent":("THK","persistent_open",("unseen-2","unseen-3","unseen-4")),
        "thinking_persistent_receding":("THK","persistent_receding",("unseen-2","unseen-3","unseen-4")),
        "switch_native":("THK","native_open",("goal-pair",)),
        "switch_persistent":("THK","persistent_open",("goal-pair",)),
    }
    for metric,(category,variant,conditions) in choices.items():
        selected=[r for r in rows if r["category"]==category and r["method"]==name and r["variant"]==variant
                  and r["condition"] in conditions]
        if metric.startswith("switch"):
            groups=defaultdict(list)
            for r in selected:
                groups[r["seed"],r["group"]].append(r)
            outcomes=[all(p["success"]=="True" for p in group) for group in groups.values() if len(group)==2]
        else:
            outcomes=[r["success"]=="True" for r in selected]
        if not outcomes:
            continue
        counts={}
        for seed in sorted({r["seed"] for r in selected}):
            block=[r for r in selected if r["seed"]==seed]
            if metric.startswith("switch"):
                relevant=[all(r["success"]=="True" for r in group) for key,group in groups.items()
                          if key[0]==seed and len(group)==2]
                counts[seed]=[sum(relevant),len(relevant)]
            else:
                counts[seed]=[sum(r["success"]=="True" for r in block),len(block)]
        yield metric,sum(outcomes),len(outcomes),counts


def main():
    output=Path(sys.argv[1])
    output.mkdir(exist_ok=False)
    individual=[]
    config=None
    seen=defaultdict(set)
    for run_name in sys.argv[2:]:
        run=Path(run_name)
        d=read(run/"decision.json")
        if not d["complete"] or not d["integrity_passed"]:
            raise RuntimeError(f"Incomplete cohort {run}")
        if config is not None and d["frozen_definition_sha256"]!=config:
            raise RuntimeError("Benchmark definitions differ across cohorts")
        config=d["frozen_definition_sha256"]
        f=read(run/"frozen_selection.json")
        rows=csvrows(run/"benchmark_queries.csv")
        runner=object.__new__(Runner)
        runner.rows=[{**r,"success":r["success"]=="True" if r["success"] else None} for r in rows]
        write(output/f"{run.name}-improvement_history.csv",runner.improvements([]))
        for name in CANDIDATES:
            finger=f["checkpoint_sha256"][name]
            if finger in seen[name]:
                raise RuntimeError("Checkpoint counted twice")
            seen[name].add(finger)
            controls={metric:(ok,n) for metric,ok,n,_ in portions(rows,"relational")}
            for metric,ok,n,counts in portions(rows,name):
                control=controls.get(metric)
                individual.append({"candidate":name,"brain_seed":f["brain_seeds"][name],
                                   "checkpoint_sha256":finger,"run":run.name,"metric":metric,
                                   "successes":ok,"n":n,"accuracy":ok/n,"task_seed_successes":json.dumps(counts),
                                   "delta_relational":ok/n-control[0]/control[1] if control else None})
    write(output/"replication.csv",individual)
    groups=defaultdict(list)
    for row in individual:
        groups[row["candidate"],row["metric"]].append(row)
    write(output/"replication_summary.csv",[
        {"candidate":k[0],"metric":k[1],"brain_individuals":len(items),
         "mean":mean(vals),"sample_sd":stdev(vals) if len(vals)>1 else None,
         "minimum":min(vals),"maximum":max(vals),"failures":sum(i["n"]-i["successes"] for i in items),
         "mean_delta_relational":mean(deltas) if deltas else None}
        for k,items in sorted(groups.items()) for vals in [[i["accuracy"] for i in items]]
        for deltas in [[i["delta_relational"] for i in items if i["delta_relational"] is not None]]
    ])
    first=Path(sys.argv[2])
    cfg=read(first/"config.json")
    delays={case.id:len(case.events)-1-max(i for i,(key,_) in enumerate(case.events) if key==case.query)
            for seed in cfg["evaluation_seeds"] for case in memory_cases(seed,cfg["memory_cases_per_seed"])}
    paired=defaultdict(list)
    for r in csvrows(first/"benchmark_queries.csv"):
        if r["category"]=="MEM":
            delay=delays[r["case"]]
            band="immediate" if delay==0 else "1-7" if delay<=7 else "8-16" if delay<=16 else "17-31"
            paired[r["method"],r["variant"],r["condition"],band].append(r["success"]=="True")
    write(output/"memory_delay_bands.csv",[
        {"candidate":k[0],"variant":k[1],"condition":k[2],"delay":k[3],"n":len(values),"accuracy":mean(values)}
        for k,values in sorted(paired.items())
    ])


if __name__=="__main__":
    main()
