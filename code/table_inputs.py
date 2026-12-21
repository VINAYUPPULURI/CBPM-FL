"""Run from CCBPM via table_comparison.py to isolate the original imports."""
from pathlib import Path
import sys, numpy as np, pandas as pd
sys.path.insert(0,str(Path('code/benchmark').resolve()))
import compare_holdout as old
import torch
cache=Path(sys.argv[1])
saved=pd.read_csv('results/comparison/selected_runs.csv')
for arm in ['offline','holdout']:
    for ds in old.m.DATA:
        src=old.m.pools(cache,ds) if arm=='offline' else old.prepare(cache,ds)
        x,y,ref=src[:3]
        for seed in old.m.SEEDS:
            torch.manual_seed(seed)
            net=old.m.IDSModel()
            net.network[0]=old.nn.Linear(x.shape[1],64)
            init=[v.detach() for v in net.parameters()]
            for part in ['iid','skew']:
                (a,b,xt,yt,*_),digest=old.m.allocate(src,seed,6,part=='skew')
                sub=saved[(saved.arm==arm)&(saved.dataset==ds)&(saved.seed==seed)&(saved.partition==part)]
                assert len(sub)==(6 if arm=='offline' else 3) and set(sub.train_hash)=={digest}
                # Independently reproduce a deterministic anchor on every panel.
                params=old.train('FedAvg',init,a,b)
                got=old.metrics(old.forward(params,xt).softmax(1)[:,1],yt)
                for key in ['tp','tn','fp','fn']:
                    assert got[key]==sub[sub.method=='FedAvg'].iloc[0][key],(arm,ds,seed,part,key)
                np.savez(cache/f'{arm}_{ds}_{seed}_{part}.npz',x=a.numpy(),y=b.numpy(),test=xt.numpy(),ty=yt.numpy(),ref=x[ref],ry=y[ref],digest=digest)
        print(arm,ds,'verified',flush=True)
