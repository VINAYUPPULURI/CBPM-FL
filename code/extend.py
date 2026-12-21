from model import *
import sys,secrets,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
base=['Proposed','F_Uniform','FedAvg','FedProx','FedDyn']
remove=['F_NoProgress','F_NoRescue','F_NoHistory','F_NoBalance']
def job(pair):
    ds,seed=pair
    with np.load('data/final/'+ds+'.npz') as f:z={k:f[k] for k in ['x','y','ref','ry']}
    with np.load('data/final/strict'+ds+'.npz') as f:X,Y=f['test'],f['ty']
    rows=[]
    for k,part in product((6,24),('IID','Skew')):
        clean=allocate(z,k,seed,part,0)[1]
        last=np.zeros_like(clean,dtype=bool)
        for rate in (0,20,40,60):
            _,y,bad,h=allocate(z,k,seed,part,rate)
            mask=y!=clean
            assert (mask>=last).all() and mask.sum()==len(bad)*round(y.shape[1]*rate/100)
            assert (mask[bad].sum(1)==round(y.shape[1]*rate/100)).all()
            last=mask
            for key in base+(remove if rate==60 and k==24 else []):
                rng=np.random.default_rng(secrets.randbits(128))
                for t,w,a,affected,retain,digest in run(key,z,k,seed,part,rate,4,rng,40):
                    assert h==digest
                    tn,fp,fn,tp=np.bincount(2*Y+(X@w>0),minlength=4)
                    rows.append([ds,seed,k,part,rate,key,t,tn,fp,fn,tp,1/(k*(a@a)),affected,h,*a])
    return pd.DataFrame(rows,columns='dataset seed k split rate method t tn fp fn tp jain affected allocation'.split()+[f'w{i}' for i in range(24)])
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        parts=[]
        for i,d in enumerate(pool.map(job,product(['CIC','NB'],range(7101,7125)))):
            parts.append(d);print(i+1,flush=True)
    tmp=Path('results/extension.tmp.gz')
    pd.concat(parts).to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace('results/extension.csv.gz')
