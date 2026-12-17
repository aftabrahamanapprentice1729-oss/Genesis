"""Secondary cleanly separated perception-to-planning and source ablations."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np

from experiment import Runner, DEFINITION, HERE, read
from benchmarks.gcb1.suite import EncodedInput, RawInput, memory_prediction
from benchmarks.gcb1.tasks import memory_cases
from src.cognition.composition import imagine, initial_belief, select
from src.cognition.synthesis import posterior
from src.cognition.logos import sha


class Layer:
    def __init__(self,encoder,name):
        self.encoder,self.name=encoder,name

    def features_at(self,observations):
        if self.name=="rate":
            stream=self.encoder.fresh()
            self.encoder.send(stream,observations,True)
            return {"native":np.asarray(stream.telemetry["rate"])}
        feature="native" if self.name=="association_off" else self.name
        return {"native":self.encoder.features_at(observations,self.name!="association_off")[feature]}


def main():
    prefix=Path(sys.argv[1])
    prefix.mkdir(exist_ok=False)
    cfg=read(DEFINITION)
    pilot=Runner(cfg,prefix,HERE/"results/frozen-reference-v1")
    pilot.setup()
    spec=read(HERE/"stress.json")
    rng=np.random.default_rng(spec["validation_seed"])
    channels={p:(int((rng.random(512)<p).sum())+.5)/513 for p in spec["rates"]}
    reference=pilot.mn.noesis
    from noesis_world import CUE, OBJECT, event
    rows=[]
    for settings in spec["worlds"]:
        split=reference.prepare(settings,3)
        for q in split.tests:
            if not q.composition.startswith("unseen-") and q.phase!="memory":
                continue
            for condition in (*spec["rates"],"missing"):
                rng=np.random.default_rng(reference.seed_for(spec["evaluation_seed"],q.id,condition))
                raw=[None]*spec["max_reads"] if condition=="missing" else [
                    q.mode^int(x<condition) for x in rng.random(spec["max_reads"])]
                for name in (*pilot.mn.ARCHITECTURES,"history","relational"):
                    memory=pilot.legacy.memory_models.get(name)
                    observed=[None if item is None else int(memory.scores(memory.value(event(CUE,item))).argmax())
                              if name in pilot.mn.ARCHITECTURES else item for item in raw]
                    decoder=pilot.legacy.fit_decoder(name)
                    look=decoder.object_scores(event(OBJECT,q.source))
                    model=pilot.legacy.model(split,name)
                    for arm in ("first","adaptive","five"):
                        start=perf_counter()
                        for i in range(len(observed)):
                            p=posterior(observed[:i+1],[channels.get(condition,.25)]*(i+1),classes=2)
                            if arm=="first" or (arm=="adaptive" and p.max()>=spec["stop_confidence"]):
                                break
                        coverage=bool(p.max()>=spec["abstention_confidence"])
                        candidate=select(imagine(model,initial_belief(p,look),q.depth),q.goal)
                        actual=split.world.run(q.mode,q.source,candidate.actions)
                        rows.append({"world":split.seed,"case":q.id,"task":q.phase,"method":name,"variant":arm,
                                     "condition":condition,"goal_success":actual[-1]==q.goal,
                                     "cue_correct":int(p.argmax())==q.mode,"coverage":coverage,"evidence_reads":i+1,
                                     "time_seconds":perf_counter()-start})
    pilot.write_csv("perception_integrated.csv",rows)
    fields=("method","variant","condition")
    from experiment import grouped
    pilot.write_csv("perception_integrated_summary.csv",[
        {**dict(zip(fields,k)),"n":len(v),**{m:mean(r[m] for r in v) for m in
          ("goal_success","cue_correct","coverage","evidence_reads")}} for k,v in grouped(rows,fields).items()])
    ablations=[]
    for name in pilot.mn.ARCHITECTURES:
        for layer in ("native","chronos","equinox","rate","compressed","association_off"):
            model=EncodedInput(Layer(pilot.legacy.encoders[name],layer))
            cases=list(memory_cases(spec["evaluation_seed"],96))
            for case in cases:
                prediction,_=memory_prediction(case,model,"learned",pilot.weights,cfg["memory_capacity"])
                ablations.append({"architecture":name,"layer":layer,"scenario_id":case.id,
                                  "family":case.family,"success":prediction==case.target,
                                  "digit_head_parameters":model.parameters})
    pilot.write_csv("refit_ablations.csv",ablations)
    pilot.write_csv("refit_ablations_summary.csv",[
        dict(architecture=k[0],layer=k[1],n=len(v),success=mean(r["success"] for r in v),
             head_parameters=v[0]["digit_head_parameters"])
        for k,v in grouped(ablations,("architecture","layer")).items()
    ])
    pilot.write_json("decision.json",{"complete":True,"seconds":perf_counter()-pilot.start,"channels":channels,
                    "checkpoint_integrity":all(pilot.before[n]==sha(p[0])
                                               for n,p in pilot.path.items())})


if __name__=="__main__":
    main()
