"""Lossless storage for the 96 processed comparison splits. No raw files needed at training time."""
from pathlib import Path
from itertools import product
import numpy as np

archive=Path('data/final/TableVI.npz')
keys=list(product(['offline','holdout'],['nb','cic'],range(1101,1113),['iid','skew']))
def tag(key):
    return '_'.join(map(str,key))

def read_panels(path=archive):
    with np.load(path,allow_pickle=False) as f:
        data=dict(f)
    for key in keys:
        prefix=tag(key)+'_'
        z={name:data[prefix+name] for name in ('x','test','ref','y','ty','ry','digest')}
        for name in ('x','test','ref'):
            z[name]=data[key[1]][z[name]]
        yield key,z

def pack(folder,path=archive):
    saved={}
    for ds in ('nb','cic'):
        index={}
        for key in keys:
            if key[1]!=ds:continue
            with np.load(folder/(tag(key)+'.npz')) as f:
                for name,v in f.items():
                    if name in ('x','test','ref'):
                        assert v.dtype==np.float32
                        width=v.shape[-1]
                        ids=[index.setdefault(row.tobytes(),len(index)) for row in v.reshape(-1,width)]
                        v=np.array(ids,dtype=np.int32).reshape(v.shape[:-1])
                    saved[tag(key)+'_'+name]=v
        saved[ds]=np.frombuffer(b''.join(index),dtype=np.float32).reshape(-1,width)
    np.savez_compressed(path,**saved)
    for key,z in read_panels(path):
        with np.load(folder/(tag(key)+'.npz')) as f:
            for k,v in z.items():
                assert f[k].dtype==v.dtype and f[k].shape==v.shape and f[k].tobytes()==v.tobytes()
    print('All 96 comparison panels matched exactly.')

if __name__=='__main__':
    import csv
    with open('results/comparison/selected_runs.csv') as source:
        expected={(r['arm'],r['dataset'],int(r['seed']),r['partition']):r['train_hash'] for r in csv.DictReader(source)}
    assert set(expected)==set(keys)
    for key,z in read_panels():
        assert str(z['digest'])==expected[key] and z['x'].shape[:2]==(6,512)
    for ds in ('NB','CIC'):
        for prefix in ('','tune','probe','strict'):
            with np.load(archive.parent/(prefix+ds+'.npz')) as f:
                for name in f.files:
                    assert np.isfinite(f[name]).all()
    print('Processed inputs ready.')
