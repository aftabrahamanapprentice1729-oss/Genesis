"""LOGOS: frozen neural cores with learned cognitive readouts.
No rewards, no privileged future inputs, no autonomous thought claim.
"""
from copy import deepcopy
from pathlib import Path
import hashlib, json
import numpy as np
from src.architectures import aeon, aeon_s2, trinity
from src.checkpointing import load
from src.checkpointing.checkpoint import state_digest

ROOT = Path(__file__).resolve().parents[2]
PATHS = {
    'TRINITY': 'checkpoints/trinity/synapse_seed172_train1200.gcp',
    'AEON': 'checkpoints/aeon/juvenile_seed46_world47000.gcp',
    'AEON-S2-K1': 'checkpoints/aeon_s2/AEON-S2-K1_seed46_world47000.gcp',
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def ridge(x,y,lam):
    x=np.c_[x,np.ones(len(x))]
    R=np.eye(x.shape[1])*lam
    R[-1,-1]=0
    return np.linalg.solve(x.T@x/len(x)+R,x.T@y/len(x))

def ids(values, upper):
    out=list(values)
    if any(not isinstance(v,(int,np.integer)) or isinstance(v,bool)
           or not 0<=v<upper for v in out):
        raise ValueError(f'Expected integer IDs 0..{upper-1}')
    return [int(v) for v in out]

def episode(symbols, actions):
    s,a=ids(symbols,4),ids(actions,2)
    if len(s)<4 or len(a)!=len(s)-1:
        raise ValueError('Need >=4 symbols and one action per transition')
    return {'symbols':s,'actions':a}

class Stream:
    def __init__(self,name,parent,perm):
        self.name=name
        self.b=deepcopy(parent)
        self.perm=perm
        self.n=0
        self.p=self.native=None
        self.telemetry={}

    def observe(self,s,mask=None):
        b=self.b
        mask=np.zeros(64,bool) if mask is None else np.asarray(mask,bool)
        if mask.shape!=(64,): raise ValueError('Expected 64-bit mask')
        if self.name=='TRINITY':
            p=b.patterns[self.perm[s]]
            r=b.observe(np.repeat(np.where(mask,-p,p)[None],5,axis=0))
            C,E=r['C'],r['E']
            pc,pe=b.pca_c,b.pca_e
            native=r['features'][:-1]
            rate=r['mean_rate']
            forwarded=r['forwarded']
        else:
            obs=np.zeros(9)
            obs[self.perm[s]]=obs[8]=1.
            b.trial.observation=obs.copy()
            b.trial.x=b.trial.adam.features(obs,b.world.energy)
            encode=b.code.encode
            b.code.encode=lambda x: np.where(mask,-encode(x),encode(x))
            try: b.observe(False)
            finally: del b.code.encode
            C,E=b.C,b.E
            pc,pe=b.feature_map.pca_c,b.feature_map.pca_e
            native=b.native_cognitive if self.name=='AEON-S2-K1' else b.z
            rate=b.brain.rate.brain.r
            forwarded=getattr(b,"forwarded",None)
        self.p=np.r_[pc.transform(C[None])[0],pe.transform(E[None])[0]]
        self.native=np.asarray(native).copy()
        self.n+=1
        self.telemetry={k:np.asarray(v,dtype=float).ravel().tolist()
                        for k,v in dict(chronos=C,equinox=E,rate=rate,
                        forwarded=forwarded,native=native,latent=self.p).items() if v is not None}
        assert np.isfinite(self.p).all() and np.isfinite(self.native).all()
        return self.p.copy(),self.native.copy()

class Head:
    def __init__(self,x,y,lam=.02):
        self.mu=x.mean(0)
        self.sd=np.where(x.std(0)>1e-6,x.std(0),1.)
        self.W=ridge(self.features(x),np.eye(4)[y],lam)
    def features(self,x):
        return np.clip((np.atleast_2d(x)-self.mu)/self.sd,-8,8)
    def probs(self,x):
        p=np.maximum(np.r_[self.features(x)[0],1.]@self.W,1e-6)
        return p/p.sum()

class Latent:
    def __init__(self,p,q,a,s):
        self.mu=p.mean(0)
        self.sd=np.where(p.std(0)>1e-6,p.std(0),1.)
        z,t=self.encode(p),self.encode(q)
        f=trinity.quadratic_features(z)
        if min(np.bincount(a,minlength=2))<4 or min(np.bincount(s,minlength=4))<4:
            raise ValueError('Training must cover both actions and all four outcomes')
        self.head=[Head(f[a==i],s[a==i]) for i in range(2)]
        self.W=np.stack([ridge(z[s==i],t[s==i],.001) for i in range(4)])
    def encode(self,p): return (p-self.mu)/self.sd
    def probs(self,z,a):
        return self.head[a].probs(trinity.quadratic_features(z[None])[0])
    def advance(self,z,s):
        q=np.r_[z,1.]@self.W[s]
        return np.clip(q,-8,8),int(np.count_nonzero(abs(q)>8))

class Logos:
    def __init__(self,name,parent,seed=701):
        if name not in PATHS: raise ValueError('Unknown architecture')
        self.name=name
        if name=='TRINITY':
            if not isinstance(parent,trinity.Trinity): raise TypeError('Expected TRINITY checkpoint')
        elif name=='AEON-S2-K1':
            if not isinstance(parent,aeon_s2.AEONS2) or parent.k!=1: raise TypeError('Expected K1 checkpoint')
        elif type(parent) is not aeon.AEON:
            raise TypeError('Expected original AEON checkpoint')
        self.parent=parent
        self.parent_digest=state_digest(parent)
        self.seed=int(seed)
        self.perm=np.random.default_rng(seed).permutation(4)
        self.training=[]
        self.model=None
        self.reset()
    @classmethod
    def from_checkpoint(cls,name,seed=701):
        path=ROOT/PATHS[name]
        obj=cls(name,load(path,trusted=True),seed)
        obj.checkpoint_sha=sha(path)
        return obj
    def reset(self):
        self.stream=Stream(self.name,self.parent,self.perm)
        self.events=[]
    def fit(self,episodes):
        data=[episode(e['symbols'],e['actions']) for e in episodes]
        P,Q,N,A,S,Y=[],[],[],[],[],[]
        for e in data:
            stream=Stream(self.name,self.parent,self.perm)
            sy,ac=e['symbols'],e['actions']
            fs=[stream.observe(s) for s in sy]
            for i in range(2,len(sy)-1):
                p,n=fs[i]
                P.append(p); Q.append(fs[i+1][0]); N.append(n)
                A.append(ac[i]); S.append(sy[i+1]); Y.append(sy[i-2])
        p,q,n,a,s,y=map(np.asarray,(P,Q,N,A,S,Y))
        model=Latent(p,q,a,s)
        recall=Head(n,y)
        native=[Head(n[a==i],s[a==i]) for i in range(2)]
        self.model,self.recall_head,self.native_heads=model,recall,native
        self.training=data
        assert state_digest(self.parent)==self.parent_digest
        return self
    def learn(self,completed_episode):
        return self.fit(self.training+[completed_episode])
    def observe(self,s,mask=None):
        s=ids([s],4)[0]
        m=np.zeros(64,bool) if mask is None else np.asarray(mask,bool)
        self.stream.observe(s,m)
        self.events.append({'symbol':s,'mask':m.astype(int).tolist()})
        return self.inspect()
    def ready(self):
        if self.model is None or self.stream.n<3:
            raise ValueError('Fit a model and observe at least three events')
    def recall(self):
        self.ready()
        return self.recall_head.probs(self.stream.native).tolist()
    def predict(self,action=0,native=False):
        self.ready()
        a=ids([action],2)[0]
        if native: return self.native_heads[a].probs(self.stream.native).tolist()
        return self.model.probs(self.model.encode(self.stream.p),a).tolist()
    def imagine(self,actions):
        self.ready()
        a=ids(actions,2)
        if not 1<=len(a)<=128: raise ValueError('Horizon must be 1..128')
        z=self.model.encode(self.stream.p)
        result=[]
        for act in a:
            p=self.model.probs(z,act)
            s=int(p.argmax())
            z,c=self.model.advance(z,s)
            result.append(dict(action=act,symbol=s,scores=p.tolist(),
                               latent=z.tolist(),clipped=c))
        return result
    def evaluate(self,actions_a,actions_b):
        return {'A':self.imagine(actions_a),'B':self.imagine(actions_b)}
    def inspect(self):
        return {'architecture':self.name,'events':self.stream.n,
                'neural':deepcopy(self.stream.telemetry)}
    def save(self,path):
        if not hasattr(self,'checkpoint_sha'):
            raise ValueError('Persistent sessions require a local checkpoint')
        data=dict(schema=1,name=self.name,seed=self.seed,
                  checkpoint_sha=self.checkpoint_sha,
                  engine_sha=sha(__file__),s2_sha=sha(aeon_s2.__file__),training=self.training,events=self.events)
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data)); tmp.replace(path)
    @classmethod
    def restore(cls,path):
        d=json.loads(Path(path).read_text())
        if d['schema']!=1 or d['engine_sha']!=sha(__file__) or d.get('s2_sha')!=sha(aeon_s2.__file__):
            raise ValueError('Incompatible LOGOS session')
        o=cls.from_checkpoint(d['name'],d['seed'])
        if o.checkpoint_sha!=d['checkpoint_sha']:
            raise ValueError('Checkpoint changed')
        o.fit(d['training'])
        for e in d['events']: o.observe(e['symbol'],e['mask'])
        return o
