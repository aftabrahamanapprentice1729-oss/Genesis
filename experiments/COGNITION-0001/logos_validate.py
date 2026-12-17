"""LOGOS end-to-end validation; one fixed checkpoint per architecture."""
from pathlib import Path
import argparse, json, csv, sys, time
from datetime import datetime
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.cognition.logos import Logos, PATHS, sha, state_digest

def next_symbol(h,a):
    # Environment only: never called by the LOGOS engine.
    return (h[-1]+h[-3]+1+2*a)%4

def dataset(seed,n,length,exploration):
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(n):
        h=rng.integers(4,size=3).tolist()
        a=rng.integers(2,size=length-1).tolist()
        while len(h)<length:
            y=next_symbol(h,a[len(h)-1])
            h.append(int(rng.integers(4)) if rng.random()<exploration else y)
        out.append(dict(symbols=h,actions=a))
    return out

class History:
    def __init__(self,data):
        self.counts=np.zeros((4,4,4,2,4))
        self.markov=np.zeros((4,2,4))
        for e in data:
            s,a=e['symbols'],e['actions']
            for t in range(2,len(s)-1):
                self.counts[(*s[t-2:t+1],a[t],s[t+1])]+=1
                self.markov[s[t],a[t],s[t+1]]+=1
    def predict(self,h,a):
        c=self.counts[(*h[-3:],a)]
        return int((c if c.sum() else self.markov[h[-1],a]).argmax())
    def imagine(self,h,actions):
        h=list(h); out=[]
        for a in actions:
            y=self.predict(h,a);out.append(y);h.append(y)
        return out

def evaluate(o,test,baseline):
    rows=[]
    for i,e in enumerate(test):
        s,a=e['symbols'],e['actions']
        o.reset()
        for v in s[:5]: o.observe(v)
        future=a[4:]
        before=state_digest(o.stream.b)
        imagined=o.imagine(future)
        alternative=[1-x for x in future]
        cf=o.evaluate(future,alternative)
        assert cf['A']==imagined and state_digest(o.stream.b)==before
        truth=s[:5].copy()
        for act in alternative: truth.append(next_symbol(truth,act))
        base_roll=baseline.imagine(s[:5],future)
        base_cf=baseline.imagine(s[:5],alternative)
        for k,act in enumerate(future):
            t=4+k
            rec=o.recall()
            pred=o.predict(act); native=o.predict(act,native=True)
            actual=s[t+1]
            rows.append(dict(episode=i,step=k+1,action=act,actual=actual,
                recall=int(np.argmax(rec)==s[t-2]),
                prediction=int(np.argmax(pred)==actual),
                native_prediction=int(np.argmax(native)==actual),
                brier=float(np.sum((np.asarray(pred)-np.eye(4)[actual])**2)),
                imagination=int(imagined[k]['symbol']==actual),
                counterfactual=int(cf['B'][k]['symbol']==truth[5+k]),
                clipped=imagined[k]['clipped'],
                history_prediction=int(baseline.predict(s[:t+1],act)==actual),
                history_imagination=int(base_roll[k]==actual),
                history_counterfactual=int(base_cf[k]==truth[5+k])))
            o.observe(actual)
    return rows

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['pilot','release'],default='pilot')
    ap.add_argument('--model',choices=['all',*PATHS],default='all')
    args=ap.parse_args()
    start=time.perf_counter()
    pilot=args.mode=='pilot'
    # Independent RNG streams, no test labels used for training.
    train=dataset(701,12 if pilot else 24,32,.15)
    extra=dataset(702,8 if pilot else 16,32,.15)
    test=dataset(703,8 if pilot else 24,37,0.)
    names=list(PATHS) if args.model=='all' else [args.model]
    hashes={k:sha(ROOT/PATHS[k]) for k in names}
    out=HERE/'logos-results'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    rows=[]; summary=[]; complete=[]
    for name in names:
        o=Logos.from_checkpoint(name)
        o.fit(train)
        for stage in ('initial','additional_experience'):
            if stage=='additional_experience':
                # Batch refit, not online synaptic updates.
                o.fit(train+extra)
            data=o.training
            rr=evaluate(o,test,History(data))
            rows.extend(dict(model=name,stage=stage,**r) for r in rr)
            summary.append(dict(model=name,stage=stage,n=len(rr),**{
                k:float(np.mean([r[k] for r in rr])) for k in rr[0]
                if k not in ('episode','step','action','actual')}))
        o.reset()
        for v in test[0]['symbols'][:5]: o.observe(v)
        snapshot=o.inspect()
        predicted=o.predict(0)
        imagined=o.imagine([0]*32)
        p=out/f'{name}.json'
        o.save(p)
        restored=Logos.restore(p)
        assert restored.inspect()==snapshot
        assert np.allclose(restored.predict(0),predicted,rtol=0,atol=1e-12)
        assert [r['symbol'] for r in restored.imagine([0]*32)]==[r['symbol'] for r in imagined]
        assert state_digest(o.parent)==o.parent_digest
        assert hashes[name]==sha(ROOT/PATHS[name])
        complete.append(name)
        write(out/'queries.csv',rows);write(out/'summary.csv',summary)
        (out/'decision.json').write_text(json.dumps(dict(
            experiment='LOGOS',mode=args.mode,completed=complete,
            complete=complete==names,elapsed=time.perf_counter()-start,
            checkpoint_hashes=hashes,restore_verified=complete,
            original_checkpoints_unchanged=all(sha(ROOT/PATHS[k])==v for k,v in hashes.items()),
            training_episodes=len(train),additional_episodes=len(extra),
            test_episodes=len(test),horizon=32,
            limits='Fixed cores; synthetic four-symbol task; action-conditioned readout; replay restore; no general intelligence claim.'),indent=2))
        print(name,summary[-2:],flush=True)
    print(out)

if __name__=='__main__': main()
