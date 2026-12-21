from model import *
from itertools import product
import pandas as pd,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
def job(x):
    ds,seed=x
    with np.load('data/final/tune'+ds+'.npz') as f:z=dict(f)
    assert 'test' not in z
    rows=[]
    for part in ('IID','Skew'):
        for h,pen,mu in product([.5,1.],[1.,4.],[.9,.95]):
            # Common simulated draws on development data only. These scores are nonprivate.
            rng=np.random.default_rng([seed,521])
            key=f'Tune:{h}:{pen}:{mu}'
            for t,w,*rest in run(key,z,6,seed,part,1,4,rng):pass
            tn,fp,fn,tp=np.bincount(2*z['vy']+(z['val']@w>0),minlength=4)
            rows.append([ds,seed,part,h,pen,mu,tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)])
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        rows=sum(pool.map(job,product(['CIC','NB'],range(6001,6009))),[])
    v=pd.DataFrame(rows,columns=['dataset','seed','split','history','penalty','momentum','macro'])
    v.to_csv('results/validation.csv',index=False)
    m=v.groupby(['history','penalty','momentum']).macro.mean().sort_values(ascending=False)
    print(m)
    Path('results/locked.json').write_text(json.dumps({'parameters':list(m.index[0]),'order':['history','penalty','momentum'],'criterion':'mean development macro F1'},indent=2))
