"""Reproduce reference individuals locally and create non-overwriting checkpoints."""
from pathlib import Path
import argparse, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.architectures import aeon, trinity
from src.checkpointing import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',choices=('both','aeon','trinity'),default='both')
    p.add_argument('--aeon-seed',type=int,default=46)
    p.add_argument('--world',type=int,default=47000)
    p.add_argument('--trinity-seed',type=int,default=172)
    p.add_argument('--train-count',type=int,default=1200)
    p.add_argument('--seconds',type=float,default=180)
    args=p.parse_args()
    a=ROOT/'checkpoints/aeon'/f'juvenile_seed{args.aeon_seed}_world{args.world}.gcp'
    t=ROOT/'checkpoints/trinity'/f'synapse_seed{args.trinity_seed}_train{args.train_count}.gcp'
    paths=[a] if args.architecture=='aeon' else [t] if args.architecture=='trinity' else [a,t]
    for path in paths:
        if path.exists(): raise FileExistsError(path)
    if a in paths:
        budget=aeon.p3.RuntimeBudget(args.seconds)
        brain=aeon.create(args.aeon_seed,args.world,budget=budget)
        result=brain.advance(aeon.JUVENILE,True,budget)
        assert result['age']==aeon.JUVENILE
        save(brain,a,label='Reproduced HOMEOSTASIS juvenile, not original historical individual')
        print('Saved:',a,flush=True)
    if t in paths:
        brain=trinity.Trinity.from_reference(args.trinity_seed,args.train_count,trinity.RuntimeBudget(args.seconds))
        save(brain,t,label='SYNAPSE CE_quadratic128 trained reference, fresh stream')
        print('Saved:',t,flush=True)

if __name__=='__main__':main()
