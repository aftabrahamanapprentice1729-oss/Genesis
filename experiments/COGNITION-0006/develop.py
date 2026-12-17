"""Produce separate, bounded independent replications using validated development."""

import json
from pathlib import Path
from time import perf_counter

from reference import HERE, ROOT

from src.architectures import aeon, aeon_s2, trinity
from src.checkpointing import save
from src.cognition.logos import sha


def main():
    cfg=json.loads((HERE/"replication.json").read_text())
    output=HERE/"research_checkpoints"
    output.mkdir(exist_ok=True)
    started=perf_counter()
    for name,cohort in cfg["cohorts"].items():
        manifest={}
        for architecture,seed in cohort.items():
            final=output/f"{architecture}_seed{seed}.gcp"
            previous=final.with_suffix(".json")
            if final.exists() and previous.exists():
                info=json.loads(previous.read_text())
                if sha(final)!=info["sha256"]:
                    raise RuntimeError("Independent checkpoint changed")
            else:
                t=perf_counter()
                remaining=cfg["total_development_seconds"]-(t-started)
                if remaining<=0:
                    raise TimeoutError("Development allocation exhausted; completed checkpoint files retained")
                budget=trinity.RuntimeBudget(min(cfg["seconds_per_checkpoint"],remaining))
                if architecture=="TRINITY-S":
                    brain=trinity.Trinity.from_reference(seed,cfg["train_events_trinity"],budget)
                    exposure=cfg["train_events_trinity"]
                else:
                    kw={} if architecture=="AEON" else {"k":1}
                    factory=aeon.create if architecture=="AEON" else aeon_s2.create
                    brain=factory(seed,cfg["world_seed"],budget=budget,**kw)
                    facts=brain.advance(cfg["juvenile_steps"],True,budget)
                    if facts["age"]!=cfg["juvenile_steps"]:
                        raise RuntimeError("Reference juvenile regimen incomplete")
                    exposure=cfg["juvenile_steps"]
                save(brain,final,label=f"GCB-1 independent {architecture} matched developmental reference")
                info={"path":str(final.relative_to(ROOT)),"sha256":sha(final),"brain_seed":seed,
                      "development_exposure":exposure,"development_world":None if architecture=="TRINITY-S" else cfg["world_seed"],
                      "development_seconds":perf_counter()-t}
                previous.write_text(json.dumps(info,indent=2)+"\n")
            manifest[architecture]=info
            print(name,architecture,seed,f"{info['development_seconds']:.2f}s",flush=True)
        (output/(name+".json")).write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
