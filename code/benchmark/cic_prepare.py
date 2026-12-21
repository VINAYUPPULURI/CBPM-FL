"""Prepare the CC BY 4.0 CIC-IoT-2023-raw subsample, random/train shard.
Source https://huggingface.co/datasets/lacg030175/CIC-IoT-2023-raw/resolve/bf5d03fd4b44bbd2c22da37007ba89f01e97efc1/random/train-00000-of-00001.parquet
"""
from prepare_sites import Path, sys, pd, np, transform, unique, digest
from sklearn.preprocessing import StandardScaler

def prepare(source,cache):
    assert digest(source)=='3c5e02a21def4991dcfa7b43eb98ba92664d376de26e7a0c443411136103d8a8'
    df=pd.read_parquet(source)
    assert (df.label==(df.Label!='BenignTraffic')).all()
    x=df.drop(columns=['label','Label','attack_class']).to_numpy(float)
    assert x.shape[1]==39
    ix=np.flatnonzero(np.isfinite(x).all(1))
    z=unique(transform(x[ix]),ix*0,df.label.to_numpy(int)[ix],ix*0,ix)
    rng=np.random.default_rng(912)
    pools=[rng.permutation(np.flatnonzero(z['label']==i)) for i in (0,1)]
    ref=np.concatenate([p[:512] for p in pools])
    # Reserve disjoint reference, test and training pools after standardization.
    x=StandardScaler().fit(z['x'][ref]).transform(z['x']).astype('f')
    h=pd.util.hash_pandas_object(pd.DataFrame(x+0.),index=False)
    ok=~h.duplicated(keep=False).to_numpy()
    pools=[p[512:][ok[p[512:]]] for p in pools]
    assert min(map(len,pools))>=5248 and np.isfinite(x).all()
    np.savez(cache/'cic.npz',x=x,y=z['label'],row=z['row'],ref=ref,a=pools[0],b=pools[1])
if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
