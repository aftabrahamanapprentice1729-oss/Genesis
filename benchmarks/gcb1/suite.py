"""Architecture-independent GCB-1 tasks, policies and paired records."""

from collections import Counter, defaultdict
from itertools import product
from statistics import mean
from time import perf_counter

import numpy as np

from benchmarks.gcb1.tasks import AlgebraWorld, memory_cases, perception_cases
from src.cognition.composition import (
    SymbolReadout, TransitionModel, fixed_rollout, imagine, initial_belief, select,
)
from src.cognition.logos import ridge
from src.cognition.synthesis import RankedMemory, posterior, trigger, uncertainty


class RawInput:
    parameters=0

    def decode(self,digits):
        return digits


class EncodedInput:
    """Fit digit heads on ordinary native observations; no task labels enter here."""

    def __init__(self,encoder):
        self.encoder=encoder
        self.heads={}
        self.cache={}
        for length in (1,2,3):
            tokens=list(product(range(4),repeat=length))
            enc=[encoder.features_at((item,))["native"] for item in tokens]
            self.heads[length]=SymbolReadout(enc,[item[-1] for item in tokens],4)
        self.parameters=sum(head.weights.size for head in self.heads.values())

    def decode(self,digits):
        if digits not in self.cache:
            self.cache[digits]=tuple(int(self.heads[end].scores(
                self.encoder.features_at((digits[:end],))["native"]).argmax()) for end in range(1,len(digits)+1))
        return self.cache[digits]


def record(cat,seed,case,method,variant,condition,success,**extra):
    return dict(category=cat,seed=seed,case=case,method=method,variant=variant,condition=condition,
                success=success,**extra)


def memory_prediction(case,frontend,arm,weights,capacity,trace=False):
    store=RankedMemory(12,capacity,arm,weights)
    steps=[]
    for key,value in case.events:
        h,l,v=frontend.decode((key//4,key%4,value))
        decoded=4*h+l
        if decoded>=12:
            continue
        written,evicted,before,after=store.observe(decoded,v)
        if trace:
            steps.append(dict(observed=[key,value],decoded=[decoded,v],write=written,evicted=evicted,
                              before=before,after=after,key_count=int(store.count[decoded])))
    h,l=frontend.decode((case.query//4,case.query%4))
    estimate=store.recall(4*h+l)
    return estimate,steps


def fit_memory(cfg,frontends):
    features,labels=[],[]
    for seed in cfg["development_seeds"]:
        for case in memory_cases(seed,cfg["memory_cases_per_seed"]):
            count=Counter()
            for position,(key,_) in enumerate(case.events,1):
                count[key]+=1
                features.append(RankedMemory.features(count[key],position/40)[1:])
                labels.append(key==case.query)
    fitted=ridge(np.array(features),np.array(labels,dtype=float),.01)
    weights=[float(fitted[-1]),*map(float,fitted[:-1])]
    variants=("fifo","periodic","novelty","learned")
    scores={}
    for arm in variants:
        observations=[memory_prediction(case,frontends["explicit"],arm,weights,cfg["memory_capacity"])[0]==case.target
                      for seed in cfg["validation_seeds"] for case in memory_cases(seed,cfg["memory_cases_per_seed"])]
        scores[arm]=sum(observations)/len(observations)
    return weights,scores,max(scores,key=scores.get)


def memory(cfg,frontends,weights,demo):
    for seed in cfg["evaluation_seeds"]:
        for case in memory_cases(seed,cfg["memory_cases_per_seed"]):
            for method,frontend in frontends.items():
                for arm in ("fifo","periodic","novelty","learned"):
                    start=perf_counter()
                    result,_=memory_prediction(case,frontend,arm,weights,cfg["memory_capacity"])
                    elapsed=perf_counter()-start
                    if method=="AEON" and arm=="learned" and (str(result==case.target) not in demo["memory"]):
                        _,steps=memory_prediction(case,frontend,arm,weights,cfg["memory_capacity"],True)
                        demo["memory"][str(result==case.target)]=dict(case=case.id,query=case.query,target=case.target,
                                                                  predicted=result,updates=steps)
                    yield record("MEM",seed,case.id,method,arm,case.family,result==case.target,
                                 coverage=result is not None,expected=case.target,prediction=result,seconds=elapsed)


def channel_fit(cfg):
    outcomes=defaultdict(list)
    for seed in cfg["validation_seeds"]:
        for _,condition,label,observed,perm in perception_cases(seed,cfg["perception_cases_per_seed"]):
            for i,x in enumerate(observed):
                if x is not None:
                    outcomes[condition,i].append(x!=perm[label])
    return {f"{condition}:{i}":(sum(values)+.5)/(len(values)+1)
            for (condition,i),values in outcomes.items()}


def perception(cfg,frontends,channels,demo):
    for seed in cfg["evaluation_seeds"]:
        for identifier,condition,label,observed,mapping in perception_cases(seed,cfg["perception_cases_per_seed"]):
            for method,frontend in frontends.items():
                for arm in ("first","three","active","five","unknown_mapping") if condition=="remapped" else (
                            "first","three","active","five"):
                    if arm=="unknown_mapping":
                        p=np.full(4,.25)
                        read=3
                    else:
                        proposals=[]
                        start=perf_counter()
                        for i,x in enumerate(observed):
                            # Supplied four labeled anchors identify the permutation in the calibrated remap arm.
                            proposals.append(mapping.index(frontend.decode((x,))[0]) if x is not None else None)
                            p=posterior(proposals,[channels.get(f"{condition}:{j}",.25) for j in range(i+1)])
                            read=i+1
                            if ((arm=="first") or (arm=="three" and read==3) or
                                (arm=="active" and p.max()>=.85)):
                                break
                    elapsed=perf_counter()-start if arm!="unknown_mapping" else 0.
                    guess=int(p.argmax())
                    correct=guess==label
                    if method=="AEON" and arm=="active" and condition in ("medium","missing","remapped"):
                        demo["perception"].setdefault(f"{condition}:{correct}",dict(
                            case=identifier,observed=observed,target=label,posterior=p.tolist(),coverage=bool(p.max()>=.75),
                            native_read_count=read))
                    yield record("PER",seed,identifier,method,arm,condition,correct,coverage=bool(p.max()>=.75),
                                 confidence=float(p.max()),brier=float(np.square(p-np.eye(4)[label]).sum()),
                                 nll=float(-np.log(max(p[label],1e-9))),evidence_reads=read,seconds=elapsed,
                                 expected=label,prediction=guess,entropy=uncertainty(p))


def initial(mode,source):
    return initial_belief(np.eye(2)[mode],np.eye(12)[source])


def heldout_probes(world,seed,n):
    rng=np.random.default_rng(seed+319)
    for i in range(n):
        m,s=map(int,[rng.integers(2),rng.integers(12)])
        actions=tuple(map(int,rng.integers(2,size=4)))
        yield i,m,s,actions,world.execute(m,s,actions)


def imagination_records(cat,seed,world,model,method,arm,n,condition="depth4"):
    for i,m,s,actions,outcomes in heldout_probes(world,seed,n):
        started=perf_counter()
        future=fixed_rollout(model,initial(m,s),actions)
        elapsed=perf_counter()-started
        yield record(cat,seed,f"{seed}:{cat}:{i}",method,arm,condition,
                     future.symbols[-1]==outcomes[-1],
                     step_accuracy=mean(a==b for a,b in zip(future.symbols,outcomes,strict=True)),
                     first_correct=future.symbols[0]==outcomes[0],confidence=float(max(future.distributions[-1])),
                     brier=float(np.square(future.distributions[-1]-np.eye(12)[outcomes[-1]]).sum()),
                     seconds=elapsed)


def offline(cfg,demo):
    for seed in cfg["evaluation_seeds"]:
        rng=np.random.default_rng(seed+800)
        world=AlgebraWorld(seed)
        source=world.rows()
        order=rng.permutation(len(source))
        n=cfg["replay_updates"]
        base=[source[i] for i in order[:n]]
        starts=[tuple(source[i][:3]) for i in order[n:n+n//2]]
        templates=[(m,s,(a,1-a)) for m,s,a in starts]
        def edges(mode,source,actions,outcomes):
            return [(mode,here,action,target) for here,action,target in
                    zip((source,*outcomes[:-1]),actions,outcomes,strict=True)]
        extra=[row for m,s,a in templates for row in edges(m,s,a,world.execute(m,s,a))]
        perm=rng.permutation(n)
        shuffle=[(*row[:3],base[j][3]) for row,j in zip(base,perm,strict=True)]
        for family in ("ridge","graph"):
            model=TransitionModel(base,12,family)
            synthetic=[]
            for _ in range(4):
                for m,s,actions in templates:
                    targets=model.sample(m,s,actions,rng)
                    chain=edges(m,s,actions,targets)
                    confidence=float(np.prod([max(model.matrices[mode,action,here])
                                              for mode,here,action,_ in chain]))
                    synthetic.append((confidence,chain))
            plain=[row for _,chain in synthetic[:n//2] for row in chain]
            filtered=[row for _,chain in sorted(synthetic,key=lambda row:-row[0])[:n//2] for row in chain]
            arms={"none":[],"real_replay":base,"shuffled":shuffle,"generated":plain,
                  "filtered":filtered,"extra_real":extra}
            demo["dream"].append(dict(seed=seed,method=family,training=base,
                                      synthetic_candidates=synthetic,offline_updates=arms))
            for arm,updates in arms.items():
                start=perf_counter()
                fit=TransitionModel(base+updates,12,family)
                elapsed=perf_counter()-start
                for r in imagination_records("DRM",seed,world,fit,family,arm,cfg["algebra_cases_per_seed"]):
                    yield {**r,"fit_seconds":elapsed,"updates":len(updates),
                           "generated_candidates":len(synthetic) if arm in ("generated","filtered") else 0}
                for i,m,s,actions,outcomes in heldout_probes(world,seed,cfg["algebra_cases_per_seed"]):
                    goal=outcomes[-1]
                    start=perf_counter()
                    chosen=select(imagine(fit,initial(m,s),4),goal)
                    actual=world.execute(m,s,chosen.actions)
                    yield record("DRM",seed,f"{seed}:drm-plan:{i}",family,arm,"planning",
                                 actual[-1]==goal,updates=len(updates),seconds=perf_counter()-start,
                                 prediction_disagreement=(chosen.symbols[-1]==goal)!=(actual[-1]==goal))


def initiative(cfg,demo):
    for seed in cfg["evaluation_seeds"]:
        world=AlgebraWorld(seed)
        rng=np.random.default_rng(seed+911)
        source=world.rows()
        base=[source[i] for i in rng.permutation(len(source))[:18]]
        opportunities=tuple(tuple(source[i][:2]) for i in rng.integers(len(source),size=cfg["initiative_opportunities"]))
        cap=cfg["initiative_limit"]
        for policy in ("none","random","periodic","external","internal","conventional_support"):
            start=perf_counter()
            observations=list(base)
            calls=[]
            selection=np.random.default_rng(seed+cfg["initiative_comparison_seed_offset"])
            random_slots=set(selection.choice(len(opportunities),cap,replace=False))
            for i,(m,s) in enumerate(opportunities):
                model=TransitionModel(observations,12,"graph")
                support=model.counts.sum(axis=-1)
                maximum=i<cfg["initiative_opportunities"]
                enabled=trigger(support,maximum,cap-len(calls),cfg["initiative_trigger_support"])
                strategies={"none":False,"random":i in random_slots,"periodic":i%2==0,
                            "external":i<cap,"internal":enabled.requested,
                            "conventional_support":support[m,:,s].min()==0}
                if not strategies[policy] or len(calls)>=cap:
                    continue
                simulated=0
                if policy in ("internal","external"):
                    # Choose one hypothesis from a bounded world-wide inventory, by predictive entropy.
                    entropy=np.array([uncertainty(row) for row in model.matrices.reshape(-1,12)]).reshape(2,2,12)
                    picked=np.unravel_index(entropy.argmax(),entropy.shape)
                    m,a,s=map(int,picked)
                    belief=initial(m,s)
                    predicted=[fixed_rollout(model,belief,(a,)).distributions[-1].tolist() for a in (0,1)]
                    simulated=2
                elif policy=="conventional_support":
                    a=int(support[m,:,s].argmin())
                    predicted=[]
                else:
                    a=int(selection.integers(2))
                    predicted=[]
                target=world.transition(m,s,a)
                observations.append((m,s,a,target))
                calls.append(dict(opportunity=i,support_empty=enabled.uncertain_cells,goal=[m,s,a],
                                  simulated=simulated,predicted=predicted,observed=target))
            demo["initiative"].append(dict(seed=seed,policy=policy,calls=calls))
            fit=TransitionModel(observations,12,"graph")
            elapsed=perf_counter()-start
            for row in imagination_records("INI",seed,world,fit,"graph",policy,cfg["algebra_cases_per_seed"]):
                yield {**row,"calls":len(calls),"simulated_evaluations":sum(c["simulated"] for c in calls),
                       "updates":len(observations)-len(base),"fit_seconds":elapsed}


def adaptation(cfg):
    for seed in cfg["evaluation_seeds"]:
        rng=np.random.default_rng(seed+477)
        previous=AlgebraWorld(seed)
        future=AlgebraWorld(seed,True)
        before=previous.rows()
        changes=future.rows()
        order=rng.permutation(len(changes))
        for budget in (0,12,24,48):
            new=[changes[i] for i in order[:budget]]
            for family in ("ridge","graph"):
                old_model=TransitionModel(before,12,family)
                recent=TransitionModel(new,12,family)
                pooled=TransitionModel(before+new,12,family)
                policies={"frozen":(old_model,old_model),"recent":(recent,recent),
                          "pooled":(pooled,pooled),"context_bank":(old_model,recent)}
                for arm,fits in policies.items():
                    for condition,model,world in zip(("old","changed"),fits,(previous,future),strict=True):
                        for r in imagination_records("LRN",seed,world,model,family,arm,cfg["algebra_cases_per_seed"],condition):
                            yield {**r,"budget":budget}
