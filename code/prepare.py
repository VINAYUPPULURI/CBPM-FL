"""Build fresh development, trusted reference and group-held-out test sets."""
import numpy as np,pandas as pd,hashlib,json,io
from pathlib import Path
from scipy.spatial import cKDTree
import sys
suffix='final/'
root=Path('DATASET')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(ds):
    if ds=='CIC':
        f=root/'CICIoT2023/train.parquet'
        sources[str(f)]=sha(f)
        assert sources[str(f)]=='3c5e02a21def4991dcfa7b43eb98ba92664d376de26e7a0c443411136103d8a8'
        df=pd.read_parquet(f)
        y=df.label.to_numpy(int)
        assert np.all(y==(df.Label!='BenignTraffic'))
        v=df.drop(columns=['label','Label','attack_class'])
        return v.to_numpy(float),y,None,list(v.columns)
    src=root/'N-BaIoT'
    f=src/'data_summary.csv'
    sources[str(f)]=sha(f)
    sizes=pd.read_csv(f,skipinitialspace=True).set_index('File Name')['Data Count']
    batch=[]
    for i in range(1,10):
        for j,kind in enumerate(['benign','gafgyt.combo','gafgyt.junk','gafgyt.scan']):
            f=src/f'{i}.{kind}.csv'
            sources[str(f)]=sha(f)
            n=int(sizes[f.name])
            ix=set(np.random.default_rng([413,i,j]).choice(n,min(n,10000 if j==0 else 4000),replace=False))
            with f.open('rb') as stream:
                buf=io.BytesIO();buf.write(next(stream))
                for k,row in enumerate(stream):
                    if k in ix:buf.write(row)
            v=pd.read_csv(io.BytesIO(buf.getvalue()))
            assert len(v)==len(ix) and v.shape[1]==115 and k+1==n
            if batch:assert cols==list(v.columns)
            else:cols=list(v.columns)
            batch.append((v.to_numpy(float),np.full(len(v),int(j>0)),np.full(len(v),i)))
    return (*[np.concatenate(a) for a in zip(*batch)],cols)
def hashes(x):return pd.util.hash_pandas_object(pd.DataFrame(x+0.),index=False).to_numpy()
def build(ds):
    a,y,device,names=read(ds)
    ok=np.isfinite(a).all(1)
    x=(np.sign(a[ok])*np.log1p(abs(a[ok]))).astype('f')
    y=y[ok];del a
    groups=device[ok] if device is not None else hashes(x.round(2))
    rng=np.random.default_rng(65319)
    devices=[2,3]
    residue=1
    test=np.isin(groups,devices) if ds=='NB' else groups%7==residue
    # Reference role fixed by the feature hash, not by training outcomes.
    h=hashes(x)
    ref=(~test)&(h%13==1)
    dev=(~test)&(~ref)
    def uniq(mask):
        ix=np.flatnonzero(mask)
        return ix[~pd.Series(h[ix]).duplicated().to_numpy()]
    def sample(ix,n):
        return np.concatenate([rng.choice(ix[y[ix]==c],n,replace=False) for c in (0,1)])
    r=sample(uniq(ref),512)
    mu=x[r].mean(0,dtype='d');sd=x[r].std(0,dtype='d')
    x=((x-mu)/np.maximum(sd,1e-6)).astype('f')
    def unique_rows(z,idx):return idx[~pd.Series(hashes(z[idx])).duplicated().to_numpy()]
    # Model inputs are bounded. Include absolute deviation and a bias coordinate.
    z=np.tanh(x/2)
    z=np.column_stack([z,np.abs(z)-np.abs(z[r]).mean(0),np.ones(len(z),'f')])
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    assert len(unique_rows(z,r))==len(r)
    d=unique_rows(z,np.r_[r,uniq(dev)])[len(r):]
    tr=sample(d,6144)
    assert len(tr)==12288
    tune=sample(np.setdiff1d(d,tr),4096)
    vt=np.r_[tune[:1024],tune[4096:5120]]
    tt=np.r_[tune[1024:4096],tune[5120:]]
    assert not np.intersect1d(tune,np.r_[tr,r]).size
    np.savez('data/final/tune'+ds+'.npz',x=z[tt],y=y[tt],ref=z[r],ry=y[r],val=z[vt],vy=y[vt],train_id=tt,val_id=vt)
    independent=np.random.default_rng(78111)
    free=np.setdiff1d(d,np.r_[tr,tune])
    probe=np.concatenate([independent.choice(free[y[free]==i],2048,replace=False) for i in (0,1)])
    np.savez('data/final/probe'+ds+'.npz',x=z[probe],y=y[probe],probe_id=probe)
    cand=unique_rows(z,uniq(test))
    candidates=cand[~np.isin(hashes(z[cand]),hashes(z[np.r_[r,d]]))]
    tree=cKDTree(x[np.r_[r,d]])
    accepted=[]
    for c in [0,1]:
        pool=rng.permutation(candidates[y[candidates]==c])
        keep=[]
        for i in range(0,len(pool),2048):
            idx=pool[i:i+2048]
            dist=tree.query(x[idx],p=np.inf,distance_upper_bound=.001000001)[0]
            keep.extend(idx[np.isinf(dist)])
            if len(keep)>=2048:break
        assert len(keep)>=2048
        accepted+=keep[:2048]
    e=np.array(accepted)
    # Separate stress panel, purged against all non-test roles plus the original test.
    remaining=np.setdiff1d(candidates,e)
    guard=np.r_[r,d,e]
    strict_tree=cKDTree(x[guard])
    keep=[]
    for c in [0,1]:
        pool=rng.permutation(remaining[y[remaining]==c])
        accepted=[]
        for i in range(0,len(pool),2048):
            ix=pool[i:i+2048]
            dist=strict_tree.query(x[ix],p=np.inf,distance_upper_bound=.010001)[0]
            accepted.extend(ix[np.isinf(dist)])
            if len(accepted)>=1024:break
        print(ds,c,len(accepted),flush=True)
        keep.extend(accepted[:1024])
    strict=np.array(keep)
    assert np.array_equal(np.bincount(y[strict]),[1024,1024])
    assert test[strict].all() and not np.intersect1d(hashes(z[strict]),hashes(z[guard])).size
    assert np.isinf(strict_tree.query(x[strict],p=np.inf,distance_upper_bound=.010001)[0]).all()
    np.savez('data/final/strict'+ds+'.npz',test=z[strict],ty=y[strict],test_id=strict)
    allids=np.r_[r,tr,e]
    assert len(np.unique(allids))==len(allids)==len(unique_rows(z,allids))
    if ds=='NB':
        assert set(groups[e])==set(devices) and not np.isin(groups[np.r_[r,tr]],devices).any()
    else:
        assert (groups[e]%7==residue).all() and (groups[np.r_[r,tr]]%7!=residue).all()
    assert not np.intersect1d(groups[e],groups[np.r_[r,tr]]).size
    dist=cKDTree(x[np.r_[r,tr]]).query(x[e],p=np.inf,distance_upper_bound=.01000001)[0]
    assert np.all(dist>.001)
    np.savez('data/'+suffix+ds+'.npz',x=z[tr],y=y[tr],ref=z[r],ry=y[r],test=z[e],ty=y[e],train_id=tr,ref_id=r,test_id=e)
    info=dict(strict_test=len(strict),strict_guard_rows=len(guard),strict_matches_at_0_01=0,dataset=ds,sampled=len(ok),excluded_nonfinite=int((~ok).sum()),features=names,dimension=z.shape[1],reference=len(r),train=len(tr),test=len(e),group_overlap=0,exact_overlap=0,within_001=0,within_01=int(sum(dist<=.01)),split=('devices 2 and 3') if ds=='NB' else 'rounded feature groups, hash mod 7 = '+str(1))
    print(ds,info['within_01'],flush=True)
    return info
if __name__=='__main__':
    sources={}
    audit=[build(d) for d in ['NB','CIC']]
    Path('results/final_splits.json').write_text(json.dumps(dict(sources=sources,audit=audit),indent=2))
