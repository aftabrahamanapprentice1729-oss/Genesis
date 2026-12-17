"""Run from GENESIS root. Compares consolidated code to historical originals."""
from pathlib import Path
import argparse, importlib.util, subprocess, sys, tempfile
from copy import deepcopy
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.architectures import aeon, trinity, adam, chronos, equinox, equinox_s, rate_s, nexus, fracta
from src.checkpointing import save, load


def equal(a,b,path='state',exact=True):
    if isinstance(a,np.ndarray):
        assert isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape,path
        if exact: np.testing.assert_array_equal(a,b,err_msg=path)
        else: np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9,err_msg=path)
    elif isinstance(a,np.random.Generator): equal(a.bit_generator.state,b.bit_generator.state,path+'.rng',exact)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a: equal(a[k],b[k],path+'.'+str(k),exact)
    elif isinstance(a,(tuple,list)):
        assert type(a)==type(b) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)): equal(x,y,path+f'[{i}]',exact)
    elif isinstance(a,(str,bytes,int,float,complex,bool,np.generic,type(None),set,frozenset)):
        if not exact and isinstance(a,(float,complex,np.floating,np.complexfloating)):
            np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9,err_msg=path)
        else: assert a==b,(path,a,b)
    elif hasattr(a,'__dict__'):
        assert type(a).__name__==type(b).__name__,path
        equal(vars(a),vars(b),path,exact)
    else: raise TypeError((path,type(a)))


def historical():
    spec=importlib.util.spec_from_file_location('migration_legacy',ROOT/'experiments/EDEN-0006B/experiment.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m


def old_new_aeon(old,seed,budget):
    oc=old.calibrate(seed,budget);nc=aeon.calibrate(seed,budget);equal(oc,nc,'calibration')
    a=old.ResidualADAM(seed,47000,'ADAM_TRINITY',oc); b=aeon.AEON(seed,47000,'ADAM_TRINITY',nc)
    equal(a,b,'newborn')
    for _ in range(6):
        equal(a.advance(100,True,budget),b.advance(100,True,budget),'juvenile_metrics');equal(a,b,'juvenile_state')
    for learning in (False,True):
        x,y=deepcopy(a),deepcopy(b)
        equal(x.advance(300,learning,budget),y.advance(300,learning,budget),'adult_metrics');equal(x,y,'adult_state')
    print(f'PASS AEON seed {seed}: calibration, 600-step development, frozen/adaptive adulthood',flush=True)
    return b


def component_tests(old):
    ch=old.e6.ch;c2=ch.c2;seed=172
    W,xy=c2.build_reference(seed);equal((W,xy),equinox.build_reference(seed),'connectivity')
    rng=np.random.default_rng(888);inputs=[rng.choice([-1,1],size=64) for _ in range(32)]+[None]*10
    for mode in ('ROT-M128','RATE-M128','RATE-M128_uncoupled','RATE64','RATE128'):
        a,b=ch.ControlledNetwork(W,mode,seed),chronos.ControlledNetwork(W,mode,seed)
        for p in inputs: equal(a.observe(p),b.observe(p),mode)
        equal(a,b,mode)
    for mode in ('EQUINOX-S63','RATE-S63'):
        a,b=ch.NativeNetwork(W,mode,seed),chronos.NativeNetwork(W,mode,seed)
        for p in inputs: equal(a.observe(p),b.observe(p),mode)
        equal(a,b,mode)
    m2=ch.m2;masks=m2.memory_masks(W,seed);equal(masks,equinox_s.memory_masks(W,seed),'masks')
    for degree in (32,63):
        a,b=np.zeros((64,64)),np.zeros((64,64))
        for p in inputs[:8]:
            m2.plasticity_update(a,p,masks[degree],'storkey');equinox_s.plasticity_update(b,p,masks[degree],'storkey');equal(a,b,'storkey')
    geo=c2.old;configs=geo.construct(42)
    for name,mod in [('NEXUS',nexus),('FRACTA',fracta)]:
        a=geo.make_lif(configs[name]['W']);b,_=mod.create(42);equal(a,b,name)
        for _ in range(20):
            current=rng.uniform(.08,.36,64);equal(a.step(current,1.),b.step(current,1.),name)
        equal(a,b,name)
    a=old.original.Trial(46,47000,600);b=adam.create(46,47000)
    equal(a.advance(60,'softmax',True),b.advance(60,'softmax',True),'ADAM metrics');equal(a,b,'ADAM state')
    print('PASS components: NEXUS, FRACTA, CHRONOS, EQUINOX, RATE, Storkey, ADAM',flush=True)


def trinity_test(old,seed,budget,train_count):
    syn=old.e6.synapse;p3=syn.p3;p1=syn.p1;p2=syn.p2;ch=syn.ch
    W,_=ch.c2.build_reference(seed);W=np.asarray(W,dtype=float);patterns=p1.make_patterns(seed+10000)
    encoder,memory,_=p1.prepare_memory(W,seed,patterns);ids,_=p3.make_world(seed+71000,train_count,changing=False)
    training=syn.collect(W,seed,patterns,encoder,memory,ids,0.,np.random.default_rng(seed+73000),budget,{},clean_reference=True)
    split=train_count//2;pc=syn.PCA(training['C'][:split],12);pe=syn.PCA(training['E'][:split],12)
    heads=syn.fit_probes(training,split,seed);X=syn.make_feature_sets(training,pc,pe,heads)['CE_quadratic128'][split:]
    fusion=p1.Fusion(X,'128',seed+40000);predictor=p2.OnlinePredictor(fusion.transform(X),ids[3:][split:],'frozen')
    t=trinity.Trinity.from_reference(seed,train_count,budget)
    equal((W,patterns,encoder,memory,pc,pe,fusion,predictor),(t.W,t.patterns,t.encoder,t.memory,t.pca_c,t.pca_e,t.fusion,t.learner),'TRINITY fit')
    test_ids,_=p3.make_world(seed+72000,100,changing=True)
    data=syn.collect(W,seed,patterns,encoder,memory,test_ids,.15,np.random.default_rng(seed+74000),budget,{})
    X=syn.make_feature_sets(data,pc,pe,heads)['CE_quadratic128'];Z=fusion.transform(X)
    obs=p3.repeated_observations(patterns[test_ids],.15,np.random.default_rng(seed+74000))
    t.learner.policy='rls';predictor.policy='rls'
    for i,o in enumerate(obs[:-1]):
        r=t.observe(o)
        if i<2: continue
        j=i-2
        np.testing.assert_allclose(r['C'],data['C'][j],rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(r['E'],data['E'][j],rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(r['mean_rate'],data['R'][j,:64],rtol=1e-10,atol=1e-11)
        np.testing.assert_array_equal(r['forwarded'],data['R'][j,64:])
        np.testing.assert_allclose(r['features'],Z[j],rtol=1e-9,atol=1e-10)
        pred,scores=predictor.predict(Z[j]);assert pred==r['prediction']
        np.testing.assert_allclose(r['scores'],scores,rtol=1e-8,atol=1e-9)
        predictor.learn(Z[j],int(test_ids[i+1]),scores);t.learn(int(test_ids[i+1]))
    equal(predictor,t.learner,'TRINITY learned predictor',exact=False)
    print(f'PASS TRINITY seed {seed}: historical fitted parameters, 97 contextual predictions and RLS updates',flush=True)
    return t


def advance_saved(name,obj):
    if name=='aeon': obj.advance(60,True,aeon.p3.RuntimeBudget(180))
    else:
        for i in range(12):
            obj.observe(np.tile(obj.patterns[i%4],(5,1)));obj.learn((i+1)%4)


def checkpoint_tests(a,t):
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for name,obj in [('aeon',a),('trinity',t)]:
            path=d/(name+'.gcp');save(obj,path,label='test');equal(obj,load(path,trusted=True),'restored '+name)
            expected=deepcopy(obj);advance_saved(name,expected)
            out=d/(name+'_resumed.gcp')
            subprocess.run([sys.executable,str(__file__),'--resume',str(path),str(out),name],cwd=ROOT,check=True)
            equal(expected,load(out,trusted=True),'cross_process '+name)
            try: load(path)
            except ValueError: pass
            else: raise AssertionError('Untrusted load accepted')
            try: save(obj,path)
            except FileExistsError: pass
            else: raise AssertionError('Existing checkpoint overwritten')
            print('PASS cross-process checkpoint continuation:',name,flush=True)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--resume':
        path,out,name=sys.argv[2:];x=load(path,trusted=True);advance_saved(name,x);save(x,out,label='resumed test');return
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    budget=aeon.p3.RuntimeBudget(360);old=historical();component_tests(old)
    for seed in ([46] if args.quick else [42,43,44,45,46]): a=old_new_aeon(old,seed,budget)
    t=trinity_test(old,172,budget,240 if args.quick else 1200);checkpoint_tests(a,t)
    print('ALL MIGRATION TESTS PASSED',flush=True)
if __name__=='__main__': main()
