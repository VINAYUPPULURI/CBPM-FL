"""Construct disjoint, source-labelled study inputs. Uses no classifier outputs."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def transform(x):
    z=(np.sign(x)*np.log1p(np.abs(x))).astype('f');z[z==0]=0
    assert np.isfinite(z).all()
    return z
def unique(X,s,y,block,row):
    h=pd.util.hash_pandas_object(pd.DataFrame(X),index=False).to_numpy()
    d=pd.DataFrame(dict(site=s,label=y,block=block,row=row,h=h))
    # Only one occurrence across clients. Exclude contradictory binary labels.
    ok=d.groupby('h').label.transform('nunique').eq(1)
    g=d[ok].sample(frac=1,random_state=513).sort_values('block',kind='stable').drop_duplicates('h')
    print('raw, conflicting rows, distinct usable',len(d),sum(~ok),len(g))
    print(pd.crosstab([g.site,g.block],g.label).to_string())
    i=g.index.to_numpy()
    return dict(x=X[i],**{k:g[k].to_numpy() for k in g.columns})
def make(nb,out):
    out.mkdir(exist_ok=True,parents=True)
    hashes={};a=[]
    families=['benign','gafgyt.combo','gafgyt.junk','gafgyt.scan']
    # Draw positions before parsing to limit memory. Three separated windows per file.
    sizes=pd.read_csv(nb/'data_summary.csv',skipinitialspace=True).set_index('File Name')['Data Count']
    hashes['data_summary.csv']=digest(nb/'data_summary.csv')
    for site in range(1,10):
        for f,fam in enumerate(families):
            import io
            name=f'{site}.{fam}.csv';file=nb/name;n=int(sizes[name])
            hashes[name]=digest(file)
            rng=np.random.default_rng([670,site,f])
            groups=[(0,.55,3600),(.60,.72,1200),(.80,1,2000)]
            if f==3:groups=[(.80,1,2000)]
            ix=np.concatenate([np.sort(rng.choice(np.arange(int(l*n),int(r*n)),size=min(k,int(r*n)-int(l*n)),replace=False)) for l,r,k in groups])
            buf=io.BytesIO()
            with file.open('rb') as stream:
                buf.write(next(stream));j=0
                for k,line in enumerate(stream):
                    if j<len(ix) and ix[j]==k:buf.write(line);j+=1
                assert k+1==n and j==len(ix)
            df=pd.read_csv(io.BytesIO(buf.getvalue()))
            if not a:cols=df.columns
            assert df.columns.equals(cols) and df.shape==(len(ix),115)
            role=np.select([ix<int(.55*n),ix<int(.72*n)],[0,1],default=2)
            a.append((transform(df.to_numpy(float)),np.full(len(ix),site),np.full(len(ix),f),role,ix))
    X,s,f,b,r=[np.concatenate(t) for t in zip(*a)]
    # Preserve family identity as an index into the source filename.
    z=unique(X,s,(f>0).astype(int),b,r+1000000*f)
    np.savez(out/'nb.npz',**z)
    (out/'sources.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':make(*map(Path,sys.argv[1:]))
