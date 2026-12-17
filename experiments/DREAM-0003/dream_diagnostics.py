"""GENESIS DREAM diagnostics. Place beside phantasia.py. Never modifies parent checkpoints or architecture source."""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime
import argparse, json, time
import numpy as np
import phantasia as ph
from src.architectures import aeon, trinity
from src.checkpointing import load, save
from src.checkpointing.checkpoint import state_digest


def dump(path, data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def stages(probe,symbol):
    o=probe.obj
    if probe.name=='TRINITY':
        pattern=o.patterns[probe.permutation[symbol]]
        r=o.observe(np.repeat(pattern[None,:],5,axis=0)); C,E=r['C'],r['E']
        p=np.r_[o.pca_c.transform(C[None])[0],o.pca_e.transform(E[None])[0]]
        X={'RATE_raw':r['mean_rate'],'RATE_forwarded':r['forwarded'],'native':r['features'][:-1]}
    else:
        obs=ph.aeon_observation(symbol,probe.permutation)
        o.trial.observation=obs.copy();o.trial.x=o.trial.adam.features(obs,o.world.energy);o.observe(False)
        C,E=o.C,o.E;f=o.feature_map
        p=np.r_[f.pca_c.transform(C[None])[0],f.pca_e.transform(E[None])[0]]
        X={'RATE_raw':o.brain.rate.brain.r.reshape(-1),'RATE_encoded':o.encoded,
           'RATE_forwarded':o.retrieve(o.encoded,count=False),'ADAM_base':o.trial.x,
           'residual':o.z,'native':np.r_[o.trial.x,o.z]}
    X.update(CHRONOS=C,EQUINOX=E,CE_raw=np.r_[C,E],CE_PCA=p,
             CE_quadratic=trinity.quadratic_features(p[None])[0])
    X={k:np.asarray(v,dtype=float).reshape(-1).copy() for k,v in X.items()}
    assert all(np.isfinite(v).all() for v in X.values())
    return X


def collect(name,obj,perm,episodes,start,budget):
    X={};Y=[]
    for seq in episodes:
        budget.check();p=ph.Probe(name,obj,perm);before=ph.protected(p.obj,name)
        for t,s in enumerate(seq[:-1]):
            x=stages(p,int(s))
            if t>=start:
                for k,v in x.items():X.setdefault(k,[]).append(v)
                Y.append((seq[t],seq[t-2],seq[t+1]))
        ph.assert_protected(before,ph.protected(p.obj,name))
    return {k:np.stack(v) for k,v in X.items()},np.array(Y,dtype=int)


def probes(X,T,Y):
    # Fit all preprocessing and decoders on training data only.
    mean=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-6,sd,1.)
    Z=np.clip((X-mean)/sd,-8,8);U=np.clip((T-mean)/sd,-8,8)
    target=np.eye(4)[Y].reshape(len(Y),12)
    F=np.c_[Z,np.ones(len(Z))];G=np.c_[U,np.ones(len(U))]
    penalty=np.eye(F.shape[1])*ph.RIDGE;penalty[-1,-1]=0
    W=np.linalg.solve(F.T@F/len(F)+penalty,F.T@target/len(F))
    yield 'linear_full',(G@W).reshape(-1,3,4).argmax(2)
    # Centered degree-2 polynomial kernel, fixed regularization.
    d=Z.shape[1];K=(1+Z@Z.T/d)**2;Kt=(1+U@Z.T/d)**2
    col=K.mean(0);grand=col.mean();K=K-col[None,:]-col[:,None]+grand
    Kt=Kt-Kt.mean(1,keepdims=True)-col[None,:]+grand
    coef=np.linalg.solve(K+len(Z)*ph.RIDGE*np.eye(len(Z)),target-target.mean(0))
    yield 'quadratic_kernel',(Kt@coef+target.mean(0)).reshape(-1,3,4).argmax(2)
    heads=[ph.Head(X,Y[:,j]) for j in range(3)]
    yield 'matched32',np.column_stack([(h.transform(T)@h.W).argmax(1) for h in heads])


def aggregate(rows,keys,metrics):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return [dict(zip(keys,k),seeds=len(g),**{m:float(np.mean([r[m] for r in g])) for m in metrics}) for k,g in sorted(groups.items())]


def finish(output,kind,rows,completed,seeds,hashes,args):
    unchanged=all(ph.sha(ph.PATHS[k])==v for k,v in hashes.items());assert unchanged
    if kind=='temporal':
        ph.write_csv(output/'temporal_probes.csv',rows)
        summary=aggregate(rows,('system','stage','method','target'),('accuracy',))
    else:
        ph.write_csv(output/'replay_ablation.csv',rows)
        summary=aggregate(rows,('condition',),('age','survived','mean_energy','sensor_mse','reward_mse','heldout_sensor_mse','heldout_reward_mse'))
    ph.write_csv(output/f'{kind}_summary.csv',summary)
    dump(output/f'{kind}_decision.json',dict(mode=args.mode,completed=completed,requested=seeds,complete=completed==seeds,checkpoint_hashes=hashes,checkpoints_unchanged=unchanged,summary=summary))


def temporal(args,output,budget,hashes):
    cfg=ph.PRESETS[args.mode];seeds=cfg['seeds'];brains={k:load(v,trusted=True) for k,v in ph.PATHS.items()};parent={k:state_digest(v) for k,v in brains.items()}
    rows=[];completed=[];task='delayed_modular'
    for seed in seeds:
        block=[]
        try:
            rng=np.random.default_rng(seed*1000+1);perm=rng.permutation(4)
            train=[ph.episode(rng,cfg['train_length'],task,.15) for _ in range(cfg['train_episodes'])]
            test=[ph.prompt_episode(rng,cfg['prompt'],cfg['horizon'],task) for _ in range(cfg['test_episodes'])]
            for name,obj in brains.items():
                X,Y=collect(name,obj,perm,train,2,budget);T,V=collect(name,obj,perm,test,cfg['prompt']-1,budget)
                assert len(V)==cfg['test_episodes']*cfg['horizon']
                for stage in X:
                    budget.check()
                    for method,pred in probes(X[stage],T[stage],Y):
                        for j,label in enumerate(('current','lag2','next')):
                            block.append(dict(seed=seed,system=name,stage=stage,method=method,target=label,width=X[stage].shape[1],test_events=len(V),accuracy=float(np.mean(pred[:,j]==V[:,j]))))
                for r in block:
                    if r['system']==name and r['stage'] in ('CE_raw','CE_PCA','native') and r['target'] in ('lag2','next') and r['method']=='matched32':print(seed,name,r['stage'],r['target'],f"{r['accuracy']:.2%}",flush=True)
            ctl=ph.controls(train)
            for name in ('MARKOV','HISTORY','ORACLE'):
                hits=[(ph.rule(seq[:t+1],task) if name=='ORACLE' else ctl(name,seq[:t+1]))==seq[t+1] for seq in test for t in range(cfg['prompt']-1,len(seq)-1)]
                block.append(dict(seed=seed,system=name,stage='explicit',method='table' if name!='ORACLE' else 'rule',target='next',width=0,test_events=len(hits),accuracy=float(np.mean(hits))))
            assert block[-1]['accuracy']==1.
        except trinity.p3.BudgetExceeded:break
        rows+=block;completed.append(seed);finish(output,'temporal',rows,completed,seeds,hashes,args)
    assert all(state_digest(brains[k])==v for k,v in parent.items())
    finish(output,'temporal',rows,completed,seeds,hashes,args)


@contextmanager
def override(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        if had:setattr(obj,name,old)
        else:delattr(obj,name)


def record(adam,steps,learning,budget):
    records=[];n=0;transition=adam.world.transition;update=adam.world_model.update
    def capture(action):
        m=adam.model_input().copy();tr=transition(action);reward=float(aeon.original.old.calculate_reward('clipped',tr))
        records.append(dict(m=m,action=int(action),reward=reward,target=np.r_[tr['observation'],reward],terminal=not bool(tr['alive']),energy=float(adam.world.energy)))
        return tr
    def check(m,action,target):
        nonlocal n
        r=records[-1];np.testing.assert_allclose(m,r['m'],rtol=1e-9,atol=1e-10);np.testing.assert_allclose(target,r['target'],rtol=1e-9,atol=1e-10);assert action==r['action'];n+=1
        return update(m,action,target)
    with override(adam.world,'transition',capture),override(adam.world_model,'update',check):result=adam.advance(steps,learning,budget)
    assert len(records)==result['age'];assert n==(len(records) if learning else 0)
    archive=[]
    for i,r in enumerate(records):
        if r['terminal']:nxt=np.zeros_like(r['m'])
        elif i+1<len(records):nxt=records[i+1]['m'].copy()
        else:continue
        archive.append(dict(r,next_m=nxt))
    return result,records,archive


def feature_values(adam,m):
    x=m[:36];z=m[36:-1];p=adam.world_model.predict_all(m).copy();p[:,:9]=np.clip(p[:,:9],0,1);p[:,9]=np.clip(p[:,9],-1,1)
    f=np.c_[np.broadcast_to(z,(4,64)),p/np.sqrt(10)]
    return adam.W@x+adam.influence*np.einsum('ad,ad->a',adam.V,f),f


def replay(adam,r,value,model):
    m=r['m'];a=r['action'];x=m[:36];q,f=feature_values(adam,m);future=0.
    if not r['terminal']:
        qn,_=feature_values(adam,r['next_m']);future=float(aeon.original.policy(qn,'softmax')@qn)
    d=r['reward']+aeon.GAMMA*future-q[a]
    if value:
        adam.W[a]+=aeon.ALPHA*d*x/max(1.,float(x@x));v=f[a];adam.V[a]+=aeon.ALPHA*adam.influence*d*v/max(1.,float(v@v))
    if model:adam.world_model.update(m,a,r['target'])
    assert all(np.isfinite(v).all() for v in adam.plastic_state())


def nonplastic(adam):
    return ph.protected(adam,'AEON')[4:]+(adam.trial.x.copy(),adam.z.copy(),adam.brain.chronos.x.copy(),adam.brain.equinox.brain.z.copy(),adam.brain.rate.brain.r.copy())


def mse(adam,records):
    E=np.stack([adam.world_model.predict_all(r['m'])[r['action']]-r['target'] for r in records]);return float(np.mean(E[:,:9]**2)),float(np.mean(E[:,9]**2))


def echo(args,output,budget,hashes):
    # Reproduce ECHO's original historical archives once, because they were not saved.
    seeds=[46] if args.mode=='pilot' else list(range(42,47));rows=[];completed=[]
    conditions={'NO_REPLAY':(False,False),'VALUE_ONLY':(True,False),'MODEL_ONLY':(False,True),'JOINT':(True,True)}
    for seed in seeds:
        block=[]
        try:
            budget.check();a=aeon.create(seed,48000+seed,budget=budget);j,_,archive=record(a,aeon.JUVENILE,True,budget);assert j['age']==600 and len(archive)>=128
            rng=np.random.default_rng(seed+92000);start=int(rng.integers(0,len(archive)-128+1));order=rng.permutation(128);shuffled=[archive[start+i] for i in order]
            _,ref,_=record(deepcopy(a),aeon.ADULT,False,budget)
            other=deepcopy(a);other.trial.rng=np.random.default_rng(seed+95123);_,hold,_=record(other,aeon.ADULT,False,budget)
            for name,(value,model) in conditions.items():
                budget.check();b=deepcopy(a);before=nonplastic(b);old=b.plastic_state()
                # Validate archive readout math against current native values before offline training.
                m=b.model_input();q,f=feature_values(b,m);np.testing.assert_allclose(f,b.action_features(),atol=1e-12);np.testing.assert_allclose(q,b.values(f),atol=1e-12)
                if value or model:
                    for i,r in enumerate(shuffled):
                        if i%16==0:budget.check()
                        replay(b,r,value,model)
                ph.assert_protected(before,nonplastic(b));new=b.plastic_state()
                if not value:
                    for i in (0,1):np.testing.assert_array_equal(old[i],new[i])
                if not model:
                    for i in (2,3):np.testing.assert_array_equal(old[i],new[i])
                sm,rm=mse(b,ref);hs,hr=mse(b,hold);r,rs,_=record(deepcopy(b),aeon.ADULT,False,budget)
                block.append(dict(seed=seed,condition=name,updates=128 if value or model else 0,age=r['age'],survived=r['survived'],mean_energy=float(np.mean([e['energy'] for e in rs])),sensor_mse=sm,reward_mse=rm,heldout_sensor_mse=hs,heldout_reward_mse=hr,reference_steps=len(ref),heldout_steps=len(hold)))
                print(seed,name,'age',r['age'],'MSE',round(sm,6),round(rm,6),flush=True)
            save(a,output/f'echo_seed{seed}_juvenile.gcp',label='ECHO-B historical reproduction')
            data={k:np.stack([r[k] for r in archive]) for k in ('m','next_m','target','action','reward','terminal')}
            data['shuffled_indices']=start+order
            for name,rs in [('reference',ref),('heldout',hold)]:
                for k in ('m','action','target'):data[name+'_'+k]=np.stack([r[k] for r in rs])
            np.savez_compressed(output/f'echo_seed{seed}_archive.npz',**data)
        except trinity.p3.BudgetExceeded:break
        rows+=block;completed.append(seed);finish(output,'replay',rows,completed,seeds,hashes,args)
    finish(output,'replay',rows,completed,seeds,hashes,args)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--test',choices=['temporal','replay'],required=True);p.add_argument('--mode',choices=['pilot','standard'],default='pilot');p.add_argument('--max-seconds',type=float);args=p.parse_args()
    output=ph.ROOT/'experiments/DREAM-0003/results'/('diagnostic_'+args.test+'_'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'));output.mkdir(parents=True,exist_ok=False)
    hashes={k:ph.sha(v) for k,v in ph.PATHS.items()};start=time.perf_counter();budget=trinity.RuntimeBudget(args.max_seconds or (60 if args.mode=='pilot' else 180))
    (temporal if args.test=='temporal' else echo)(args,output,budget,hashes)
    print('Elapsed:',round(time.perf_counter()-start,3),'s; Results:',output,flush=True)

if __name__=='__main__':main()
