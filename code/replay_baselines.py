"""Recompute the historical comparison from the fixed processed assignments."""
from pathlib import Path
import sys
from panels import read_panels
sys.path.insert(0,str(Path(__file__).resolve().parent/'benchmark'))
import compare_holdout as old
import torch
import pandas as pd

def replay(limit=False):
    for (arm,ds,seed,part),z in read_panels():
        if limit and (seed!=1101 or part!='iid'):continue
        x,y,xt,yt=[torch.from_numpy(z[k]) for k in ('x','y','test','ty')]
        torch.manual_seed(seed)
        net=old.m.IDSModel()
        net.network[0]=old.nn.Linear(x.shape[-1],64)
        init=[v.detach() for v in net.parameters()]
        methods=['AQA','FedAvg','FedProx']
        if arm=='offline':methods+=['R13','R15','R16']
        for method in methods:
            if method in ('R15','R16'):
                torch.manual_seed(seed)
                model=old.fit(method,x,y)
                with torch.no_grad():
                    logits=model(xt)
                    score=logits[:,0].sigmoid() if method=='R15' else logits.softmax(1)[:,1]
            else:
                params=old.train(method,init,x,y)
                score=old.forward(params,xt).softmax(1)[:,1]
            yield dict(dataset=ds,seed=seed,partition=part,train_hash=str(z['digest']),method=method,
                       **old.metrics(score,yt),arm=arm)

if __name__=='__main__':
    sample='--sample' in sys.argv
    df=pd.DataFrame(replay(sample))
    assert len(df)==(18 if sample else 432)
    target=Path('results/comparison/selected_runs.csv')
    if '--replace' in sys.argv:
        if sample:raise ValueError('Cannot save a partial result.')
        df.to_csv(target.with_suffix('.tmp'),index=False)
        target.with_suffix('.tmp').replace(target)
    else:
        keys=['dataset','seed','partition','arm','method','train_hash']
        cols=['tn','fp','fn','tp']
        orig=pd.read_csv(target).set_index(keys)[cols]
        actual=df.set_index(keys)[cols]
        pd.testing.assert_frame_equal(actual,orig.loc[actual.index])
        print(len(df),'historical runs reproduced')
