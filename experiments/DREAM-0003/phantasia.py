"""GENESIS DREAM-0003 — PHANTASIA
Matched frozen-representation prediction and internally fed rollouts.
Uses locally created trusted checkpoints. No source changes or retraining of cores.
"""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import argparse, csv, hashlib, json, sys, time
import numpy as np

# Works in the experiment directory or directly in the project root.
HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, *HERE.parents)
             if (p/'src/architectures/trinity.py').is_file()), None)
if ROOT is None:
    raise RuntimeError('Place phantasia.py inside the Genesis project.')
sys.path.insert(0, str(ROOT))
from src.architectures import aeon, trinity
from src.checkpointing import load

PATHS = {
    'AEON': ROOT/'checkpoints/aeon/juvenile_seed46_world47000.gcp',
    'TRINITY': ROOT/'checkpoints/trinity/synapse_seed172_train1200.gcp',
}
PRESETS = {
    'pilot': dict(seeds=[202], train_episodes=12, train_length=24,
                  test_episodes=12, prompt=5, horizon=8, seconds=45),
    'standard': dict(seeds=list(range(202,207)), train_episodes=20,
                     train_length=32, test_episodes=24, prompt=5,
                     horizon=8, seconds=180),
}
TASKS = ('transition', 'delayed_modular')
WIDTH = 32
RIDGE = 0.02


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rule(history, task):
    if task == 'transition':
        return (int(history[-1])+1) % 4
    # New deterministic rule; not SYNAPSE's original delayed XOR.
    return (int(history[-1])+int(history[-3])+1) % 4


def episode(rng, n, task, exploration=0.0):
    ids = rng.integers(0, 4, size=3).tolist()
    while len(ids) < n:
        y = rule(ids, task)
        if exploration and rng.random() < exploration:
            y = int(rng.integers(4))
        ids.append(y)
    return np.array(ids, dtype=int)


def prompt_episode(rng, prompt, horizon, task):
    ids = rng.integers(0, 4, size=prompt).tolist()
    for _ in range(horizon):
        ids.append(rule(ids, task))
    return np.array(ids, dtype=int)


def aeon_observation(symbol, permutation):
    # Four legal EDEN-style sensory patterns: one food direction,
    # no blocked directions, constant bias sensor. No future labels.
    obs = np.zeros(9)
    obs[int(permutation[symbol])] = 1.0
    obs[8] = 1.0
    return obs


class Probe:
    def __init__(self, name, checkpoint, permutation):
        self.name = name
        self.obj = deepcopy(checkpoint)
        self.permutation = permutation

    def observe(self, symbol):
        obj = self.obj
        if self.name == 'TRINITY':
            pattern = obj.patterns[self.permutation[symbol]]
            # Five identical observations; no privileged clean_reference.
            result = obj.observe(np.repeat(pattern[None, :], 5, axis=0))
            x = result['features'][:-1]  # drop native bias; common head adds one
        else:
            obs = aeon_observation(symbol, self.permutation)
            # Virtual sensory probe: advance BOTH native feature pathways.
            # Body energy held at checkpoint value, no world.transition().
            obj.trial.observation = obs.copy()
            obj.trial.x = obj.trial.adam.features(obs, obj.world.energy)
            obj.observe(False)
            x = np.concatenate((obj.trial.x, obj.z))
        x = np.asarray(x, dtype=float).copy()
        assert x.shape == ((128,) if self.name == 'TRINITY' else (100,))
        assert np.all(np.isfinite(x))
        return x


def protected(obj, name):
    if name == 'AEON':
        # Full world state includes its RNG; no real actions are taken.
        return (obj.W.copy(), obj.V.copy(), obj.world_model.W.copy(),
                obj.world_model.P.copy(), obj.memory.W.copy(),
                obj.encoder.W.copy(), obj.memory.writes,
                deepcopy({k:v for k,v in vars(obj.world).items() if k != "rng"}),
                deepcopy(obj.world.rng.bit_generator.state),
                deepcopy(obj.trial.rng.bit_generator.state))
    return (obj.memory.W.copy(), obj.encoder.W.copy(),
            obj.learner.W.copy(), obj.learner.P.copy(), obj.memory.writes)


def assert_protected(before, after):
    assert len(before) == len(after)
    for a,b in zip(before, after):
        if isinstance(a,np.ndarray):
            assert np.array_equal(a,b), 'Frozen parameter changed'
        else:
            assert a == b, 'Frozen state changed'


class Head:
    """Same 32-feature ridge readout for both native representations.
    Fit preprocessing on TRAIN only, with zero padding for low-rank cases.
    """
    def __init__(self, X, y):
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self.std = np.where(sd > 1e-6, sd, 1.0)
        Z = np.clip((X-self.mean)/self.std,-8,8)
        _,_,V = np.linalg.svd(Z, full_matrices=False)
        self.projection = V[:WIDTH].T
        F = self.transform(X)
        penalty = np.eye(F.shape[1]) * RIDGE
        penalty[-1,-1] = 0
        self.W = np.linalg.solve(F.T@F/len(F)+penalty,
                                 F.T@np.eye(4)[y]/len(F))
        assert self.W.shape == (WIDTH+1,4)
        assert np.isfinite(self.W).all()

    def transform(self, X):
        Z = np.clip((np.atleast_2d(X)-self.mean)/self.std,-8,8)
        F = Z @ self.projection
        if F.shape[1] < WIDTH:
            F = np.pad(F,((0,0),(0,WIDTH-F.shape[1])))
        return np.column_stack((F,np.ones(len(F))))

    def predict(self, x):
        return int(np.argmax(self.transform(x)[0] @ self.W))


def train_head(name, checkpoint, permutation, episodes, budget):
    X,y = [],[]
    for seq in episodes:
        budget.check()
        probe = Probe(name,checkpoint,permutation)
        before = protected(probe.obj,name)
        for t,s in enumerate(seq[:-1]):
            x = probe.observe(s)
            if t >= 2:
                X.append(x); y.append(seq[t+1])
        assert_protected(before, protected(probe.obj,name))
    return Head(np.stack(X),np.asarray(y))


def controls(train):
    # Learned current-symbol and explicit 3-symbol history tables.
    # Both use precisely the same training labels as the neural heads.
    markov = np.zeros((4,4),int)
    history = np.zeros((4,4,4,4),int)
    for seq in train:
        for t in range(2,len(seq)-1):
            a,b,c = seq[t-2:t+1]
            y=seq[t+1]
            markov[c,y]+=1
            history[a,b,c,y]+=1
    def predict(name, h):
        if name=='MARKOV':
            return int(markov[h[-1]].argmax())
        counts=history[tuple(h[-3:])]
        return int(counts.argmax() if counts.sum() else markov[h[-1]].argmax())
    return predict


def evaluation(name, checkpoint, head, permutation, seq, task,
               prompt, horizon, control, budget):
    # Teacher-forced and imagined paths fork the SAME checkpoint and prompt.
    neural = name in ('AEON','TRINITY')
    base = Probe(name,checkpoint,permutation) if neural else None
    before = protected(base.obj,name) if neural else None
    observed = list(map(int,seq[:prompt]))
    if neural:
        for s in observed: x=base.observe(s)
    teacher = deepcopy(base) if neural else None
    imagined = deepcopy(base) if neural else None
    tx=ix=x if neural else None
    th=observed.copy(); ih=observed.copy()
    rows=[]
    for k in range(horizon):
        budget.check()
        actual=int(seq[prompt+k])
        if neural:
            tp=head.predict(tx); ip=head.predict(ix)
        elif name=='ORACLE':
            tp=rule(th,task); ip=rule(ih,task)
        else:
            tp=control(name,th); ip=control(name,ih)
        # Evaluate local rule compliance separately from matching the real path.
        coherent = ip == rule(ih,task)
        rows.append(dict(step=k+1,actual=actual,teacher=tp,imagined=ip,
                         teacher_correct=int(tp==actual),
                         imagined_correct=int(ip==actual),
                         coherent=int(coherent)))
        th.append(actual); ih.append(ip)
        if neural and k+1<horizon:
            tx=teacher.observe(actual)
            ix=imagined.observe(ip)  # ONLY self-generated symbol, never actual!
    if neural:
        for branch in (base,teacher,imagined):
            assert_protected(before, protected(branch.obj,name))
    return rows


def write_csv(path, rows):
    if not rows:return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def summarize(rows):
    out=[]
    for seed,task,system in sorted({(r['seed'],r['task'],r['system']) for r in rows}):
        g=[r for r in rows if (r['seed'],r['task'],r['system'])==(seed,task,system)]
        by={i:[r for r in g if r['episode']==i] for i in sorted({r['episode'] for r in g})}
        prefixes=[]
        for episode_rows in by.values():
            n=0
            for r in episode_rows:
                if not r['imagined_correct']:break
                n+=1
            prefixes.append(n)
        out.append(dict(seed=seed,task=task,system=system,episodes=len(by),
                        teacher_accuracy=float(np.mean([r['teacher_correct'] for r in g])),
                        rollout_accuracy=float(np.mean([r['imagined_correct'] for r in g])),
                        coherence=float(np.mean([r['coherent'] for r in g])),
                        full_sequence=float(np.mean([all(r['imagined_correct'] for r in v) for v in by.values()])),
                        mean_correct_prefix=float(np.mean(prefixes))))
    return out


def save_results(output,rows,completed,config,start,hashes):
    summary=summarize(rows)
    write_csv(output/'rollouts.csv',rows)
    write_csv(output/'seed_summary.csv',summary)
    aggregate=[]
    for task,system in sorted({(r['task'],r['system']) for r in summary}):
        g=[r for r in summary if r['task']==task and r['system']==system]
        aggregate.append(dict(task=task,system=system,seeds=len(g),**{
            k:float(np.mean([r[k] for r in g])) for k in
            ('teacher_accuracy','rollout_accuracy','coherence','full_sequence','mean_correct_prefix')}))
    write_csv(output/'summary.csv',aggregate)
    comparisons=[]
    for task in TASKS:
        for candidate,control in [('AEON','TRINITY'),('AEON','MARKOV'),('TRINITY','MARKOV')]:
            for metric in ('teacher_accuracy','rollout_accuracy','full_sequence'):
                a={r['seed']:r[metric] for r in summary if r['task']==task and r['system']==candidate}
                b={r['seed']:r[metric] for r in summary if r['task']==task and r['system']==control}
                ds=np.array([a[s]-b[s] for s in sorted(a.keys()&b.keys())])
                if len(ds): comparisons.append(dict(task=task,candidate=candidate,control=control,metric=metric,
                    mean_difference=float(ds.mean()),wins=int((ds>1e-12).sum()),ties=int((abs(ds)<=1e-12).sum()),losses=int((ds< -1e-12).sum())))
    write_csv(output/'paired.csv',comparisons)
    info=dict(experiment='DREAM-0003',name='PHANTASIA',config=config,completed_seeds=completed,
              complete=completed==config['seeds'],elapsed_seconds=time.perf_counter()-start,
              checkpoint_sha256=hashes,checkpoints_unchanged=all(sha(PATHS[k])==v for k,v in hashes.items()),
              summary=aggregate,paired=comparisons,
              limitations='One pretrained checkpoint per architecture; seeds vary task data, not brain topology. External clock and new matched readout; no autonomous dream initiation or native world-model replay.')
    assert info['checkpoints_unchanged']
    tmp=output/'decision.tmp';tmp.write_text(json.dumps(info,indent=2));tmp.replace(output/'decision.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=PRESETS,default='pilot')
    p.add_argument('--max-seconds',type=float)
    args=p.parse_args();config=deepcopy(PRESETS[args.mode])
    if args.max_seconds is not None:config['seconds']=args.max_seconds
    start=time.perf_counter();budget=trinity.RuntimeBudget(config['seconds'])
    output=ROOT/'experiments/DREAM-0003/results'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True,exist_ok=False)
    hashes={k:sha(v) for k,v in PATHS.items()}
    brains={k:load(v,trusted=True) for k,v in PATHS.items()}
    assert isinstance(brains['AEON'],aeon.AEON)
    assert isinstance(brains['TRINITY'],trinity.Trinity)
    assert brains['AEON'].world.age==600
    assert brains['TRINITY'].patterns.shape==(4,64)
    # No mutation of the loaded parent objects, even in memory.
    parent={k:protected(v,k) for k,v in brains.items()}
    rows=[];completed=[]
    print('=== DREAM-0003 PHANTASIA ===',flush=True)
    save_results(output,rows,completed,config,start,hashes)
    for seed in config['seeds']:
        block=[]
        try:
            for j,task in enumerate(TASKS):
                rng=np.random.default_rng(seed*1000+j)
                perm=rng.permutation(4)
                train=[episode(rng,config['train_length'],task,0.15) for _ in range(config['train_episodes'])]
                # Training uses actual labels; exploratory jumps broaden the visited histories.
                tests=[prompt_episode(rng,config['prompt'],config['horizon'],task) for _ in range(config['test_episodes'])]
                control=controls(train)
                heads={k:train_head(k,v,perm,train,budget) for k,v in brains.items()}
                for name in ('AEON','TRINITY','MARKOV','HISTORY','ORACLE'):
                    for i,seq in enumerate(tests):
                        result=evaluation(name,brains.get(name),heads.get(name),perm,seq,task,
                                          config['prompt'],config['horizon'],control,budget)
                        for r in result:block.append(dict(seed=seed,task=task,system=name,episode=i,**r))
                for r in summarize(block):
                    if r['task']==task:
                        print(f"{seed} {task:16s} {r['system']:8s} | one-step {r['teacher_accuracy']:.1%} | rollout {r['rollout_accuracy']:.1%} | coherent {r['coherence']:.1%} | exact sequence {r['full_sequence']:.1%}",flush=True)
                assert all(r['imagined_correct']==1 for r in block if r['system']=='ORACLE')
        except trinity.p3.BudgetExceeded:
            print('Budget reached; incomplete seed excluded.',flush=True);break
        rows.extend(block);completed.append(seed)
        for k,v in brains.items():assert_protected(parent[k],protected(v,k))
        save_results(output,rows,completed,config,start,hashes)
    save_results(output,rows,completed,config,start,hashes)
    print('Completed:',completed,'Elapsed:',round(time.perf_counter()-start,2),'s',flush=True)
    print('Results:',output,flush=True)

if __name__=='__main__':main()
