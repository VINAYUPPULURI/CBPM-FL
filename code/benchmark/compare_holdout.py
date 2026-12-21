"""Exploratory source holdouts. Table VI."""
from compare_rules import *
from prepare_sites import transform,digest
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree

def prepare(path,d):
    rng=np.random.default_rng(314159)
    if d=='nb':
        # No conflicting labels in the global N-BaIoT sample. Use held-out devices for evaluation.
        z=np.load(path/'nb.npz')
        x,y=z['x'],z['label'].astype(int)
        group=z['site']
        chosen=group>=8
    else:
        raw=Path('DATASET/CICIoT2023/train.parquet')
        assert digest(raw)=='3c5e02a21def4991dcfa7b43eb98ba92664d376de26e7a0c443411136103d8a8'
        a=pd.read_parquet(raw)
        v=a.drop(columns=['label','Label','attack_class']).to_numpy(float)
        ix=np.isfinite(v).all(1)
        x=transform(v[ix]);y=a.label.to_numpy(int)[ix]
        group=pd.util.hash_pandas_object(pd.DataFrame(x.round(2)+0.),index=False).to_numpy()
        chosen=group%5==0
    # Keep first feature occurrence independent of labels, even in ambiguous groups.
    unique=~pd.util.hash_pandas_object(pd.DataFrame(x+0.),index=False).duplicated().to_numpy()
    pool=lambda mask:[rng.permutation(np.flatnonzero(unique & mask & (y==i))) for i in (0,1)]
    g=pool(~chosen)
    nref=512 if d=='cic' else 256
    ref=np.concatenate([v[:nref] for v in g])
    x=StandardScaler().fit(x[ref]).transform(x).astype('f')
    hs=pd.util.hash_pandas_object(pd.DataFrame(x+0.),index=False)
    valid=~hs.duplicated(keep=False).to_numpy()
    g=[v[nref:][valid[v[nref:]]] for v in g]
    cand=pool(chosen & valid)
    # Exclude test inputs within 0.001 of any training or reference candidate in every scaled feature.
    # CIC lacks host identifiers. Its grouping is a feature-similarity proxy only.
    tree=cKDTree(x[np.concatenate([ref,*g])])
    tests=[]
    for candidates in cand:
        keep=[]
        for j in range(0,len(candidates),2048):
            batch=candidates[j:j+2048]
            dist=tree.query(x[batch],p=np.inf,distance_upper_bound=.001000001)[0]
            keep.extend(batch[~np.isfinite(dist)])
            if len(keep)>=1024:break
        print(d,'eligible sampled',len(keep),flush=True)
        tests.append(keep[:1024])
    assert min(map(len,tests))==1024
    e=np.concatenate(tests)
    assert not set(group[e]).intersection(group[np.concatenate([ref,*g])])
    return x,y,ref,e,np.array([],dtype=int),g,1536

if __name__=='__main__':
    rows=[]
    for d in sys.argv[2:]:
        src=prepare(Path(sys.argv[1]),d)
        for seed in m.SEEDS:
            torch.manual_seed(seed)
            net=m.IDSModel()
            net.network[0]=nn.Linear(src[0].shape[1],64)
            init=[v.detach() for v in net.parameters()]
            for part in ['iid','skew']:
                (x,y,xt,yt,*_),digest0=m.allocate(src,seed,6,part=='skew')
                for key in ['AQA','FedAvg','FedProx']:
                    b=train(key,init,x,y)
                    rows.append(dict(dataset=d,seed=seed,partition=part,train_hash=digest0,method=key,**metrics(forward(b,xt).softmax(1)[:,1],yt)))
        pd.DataFrame([r for r in rows if r['dataset']==d]).to_csv(OUT/('holdout_'+d+'.csv'),index=False)
