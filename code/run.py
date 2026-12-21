from model import *
from pathlib import Path
import pandas as pd,sys,secrets
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import rankdata
def job(arg):
    ds,seed=arg
    with np.load('data/final/'+ds+'.npz') as f:z=dict(f)
    for col in ('x','ref','test'):
        assert np.isfinite(z[col]).all() and np.max(np.linalg.norm(z[col],axis=1))<=1.000001
    xt=z['test'];yt=z['ty']
    assert np.array_equal(np.bincount(yt),[2048]*2)
    with np.load('data/final/probe'+ds+'.npz') as f:probe=dict(f)
    rows=[]
    for k in (6,12):
      for split in ('IID','Skew'):
       for b,flip in [(2,1),(4,1),(8,1)]+([(4,0)] if k==6 else []):
        methods=METHODS
        if k==6 and b==4 and flip:methods=methods+REMOVED
        for key in methods:
            rng=np.random.default_rng(secrets.randbits(128))
            for t,w,a,bad,retain,h in run(key,z,k,seed,split,flip,b,rng):
                score=xt@w
                tn,fp,fn,tp=np.bincount(2*yt+(score>0),minlength=4)
                f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)
                j=1/(k*(a@a)) if a is not None else None
                if key in ('Plane','Plane-M','Proposed'):assert j>=.7-1e-6
                row=dict(dataset=ds,seed=seed,k=k,split=split,b=b,flip=flip,method=key,t=t,tn=tn,fp=fp,fn=fn,tp=tp,
                         accuracy=(tp+tn)/len(yt),precision=tp/max(tp+fp,1),recall=tp/2048,fpr=fp/2048,macro=f1,
                         jain=j,affected_weight=bad,retain=retain,allocation=h)
                if a is not None:row.update({f'w{i}':v for i,v in enumerate(a)})
                if t==20 and key in ('Proposed','FedAvg','FedProx'):
                    member=(z['x']@w)*(2*z['y']-1)
                    non=(probe['x']@w)*(2*probe['y']-1)
                    ranks=rankdata(np.r_[member,non]);n=len(member)
                    row['membership_auc']=(ranks[:n].sum()-n*(n+1)/2)/(n*len(non))
                rows.append(row)
    tab=pd.DataFrame(rows)
    assert len(tab)==20*(14*len(METHODS)+2*len(REMOVED))
    return tab
if __name__=='__main__':
    todo=[(d,s) for d in ['CIC','NB'] for s in range(6101,6125)]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        df=pd.concat(pool.map(job,todo),ignore_index=True)
    tmp=Path('results/rounds.tmp.gz')
    df.to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace('results/rounds.csv.gz')
