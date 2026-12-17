"""Read-only historical reference reproduction, writing only into SYNTHESIS."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def module(name, path):
    path = Path(path)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def read(name):
    return json.loads(Path(name).read_text())


def csvrows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def snapshot():
    binaries = sorted((ROOT / "checkpoints").glob("*/*.gcp"))
    files = [*binaries, *sorted((ROOT / "src").rglob("*.py"))]
    files += [ROOT / f for f in ("GENESIS_CONTEXT.md", "ARCHITECTURES.md", "LOGOS_INSTALL.md")]
    for number in range(1, 6):
        exp = ROOT / "experiments" / f"COGNITION-{number:04}"
        files.extend(exp.glob("*.py"))
        files.extend(p for p in exp.glob("*.json") if p.stat().st_size)
        files.extend(exp.glob("*/**/decision.json"))
    return {
        "git_status": subprocess.run(["git", "status", "--short", "--branch"], cwd=ROOT,
                                     text=True, capture_output=True, check=True).stdout,
        "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }


def reproduce(out):
    start = perf_counter()
    records = []
    logs = module("gcb_earlier_logos", ROOT/"experiments/COGNITION-0001/logos_validate.py")
    archive = next((ROOT/"experiments/COGNITION-0001/logos-results").glob("*/summary.csv"))
    archived = {(r["model"], r["stage"]):r for r in csvrows(archive)}
    train, test = logs.dataset(701, 12, 32, .15), logs.dataset(703, 8, 37, 0.)
    for name in logs.PATHS:
        t = perf_counter()
        brain = logs.Logos.from_checkpoint(name).fit(train)
        rows = logs.evaluate(brain, test, logs.History(train))
        for metric in ("recall","prediction","imagination","counterfactual"):
            value = sum(r[metric] for r in rows)/len(rows)
            assert value == float(archived[name,"initial"][metric])
            records.append(["LOGOS",name,metric,value,len(rows),perf_counter()-t])
    print("LOGOS initial reproduced", flush=True)

    sop = module("gcb_earlier_sophia", ROOT/"experiments/COGNITION-0003/experiment.py")
    cfg = read(sop.HERE/"config.json")
    pilot = sop.Pilot(cfg,out)
    earlier = {(r["scenario_id"],r["method"],r["horizon"]):r for r in csvrows(sop.PREVIOUS_RUN/"queries.csv")}
    for spec in cfg["task_splits"]:
        split = sop.prepare_split(spec,cfg)
        pilot.fits(split)
        for name in sop.ARCHITECTURES:
            t = perf_counter()
            for q in split.scenarios:
                pilot.run_tree(split,q,split.fits[name],sop.STAGES[0],("baseline",))
            matched = [r for r in pilot.rows if r["method"]==name and r["task_seed"]==split.seed and r["variant"]=="baseline"]
            for r in matched:
                prior=earlier[r["scenario_id"],name,str(r["horizon"])]
                assert list(r["actions"])==json.loads(prior["actions"]) and list(r["actual_symbols"])==json.loads(prior["actual_symbols"])
            for horizon in (4,8):
                sub=[r for r in matched if r["horizon"]==horizon and r["reachable"]]
                records.append(["SOPHIA",name,f"seed{split.seed}_h{horizon}_modal",
                                sum(r["actual_success"] for r in sub)/len(sub),len(sub),perf_counter()-t])
    print("SOPHIA modal action sequences reproduced", flush=True)

    mn = module("gcb_earlier_mnemosyne", ROOT/"experiments/COGNITION-0005/experiment.py")
    mc = read(mn.HERE/"config.json")
    mem = mn.Pilot(mc,out)
    mem.setup()
    mem.memory_learning()
    archive = ROOT/"experiments/COGNITION-0005/results/20261217-133712-041326/queries.csv"
    earlier = {(r["world_seed"],r["scenario_id"],r["method"],r["stage"],r["memory_arm"]):r
               for r in csvrows(archive) if r["policy"]=="open" and r["condition"]=="clean"}
    for settings in mc["task_splits"]+mc["fresh_splits"]:
        mem.partition="historical" if settings in mc["task_splits"] else "fresh"
        split=mn.noesis.prepare(settings,mc["compositions_per_depth"])
        for name in mn.ARCHITECTURES:
            for arm in ("full","persistent"):
                t=perf_counter()
                rows=[]
                for q in split.tests:
                    if q.phase not in ("memory","test"):
                        continue
                    stage="memory" if q.phase=="memory" else "composition"
                    row=mem.evaluate(split,q,name,stage,arm)
                    ref=earlier[str(split.seed),q.id,name,stage,arm]
                    assert list(row["actions"])==json.loads(ref["actions"]) and list(row["actual"])==json.loads(ref["actual"])
                    rows.append(row)
                for kind in ("memory","composition"):
                    matches=[r for r in rows if r["stage"]==kind and (kind!="composition" or r["composition"].startswith("unseen"))]
                    records.append(["NOESIS/MNEMOSYNE",name,f"{split.seed}_{arm}_{kind}",
                                    sum(r["actual_success"] for r in matches)/len(matches),len(matches),perf_counter()-t])
    print("NOESIS and MNEMOSYNE matched outcomes reproduced", flush=True)
    with (out/"frozen_reference.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["experiment","candidate","metric","value","n","block_seconds"])
        writer.writerows(records)
    (out/"reference_resources.json").write_text(json.dumps({
        "seconds": perf_counter()-start, "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "records":len(records)},indent=2)+"\n")


if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=False)
    (out/"repository_snapshot.json").write_text(json.dumps(snapshot(),indent=2)+"\n")
    reproduce(out)
