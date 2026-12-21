from model import *
from pathlib import Path
import pandas as pd
from scipy.stats import ttest_rel,t as student,binomtest
R=Path('results')
fields=['dataset','k','split','b','flip']
metrics=['accuracy','precision','recall','macro','fpr','jain','affected_weight','retain']
def holm(x):
    # Keep undefined comparisons in the family size, but never reject them.
    a=x.to_numpy(dtype=float)
    missing=np.isnan(a)
    a=np.where(missing,1.,a)
    order=a.argsort()
    adjusted=np.minimum(1,np.maximum.accumulate(a[order]*np.arange(len(a),0,-1)))[order.argsort()]
    return np.where(missing,np.nan,adjusted)
def paired(x,y,n=24):
    assert x.index.equals(y.index) and len(x)==n and not x.isna().any() and not y.isna().any()
    v=np.round(np.array(x-y)*100,9)
    r=np.rint(2*rankdata(abs(v[v!=0]))).astype(int)
    hist=np.array([1],dtype=np.int64)
    for i in r:hist=np.pad(hist,(0,i))+np.pad(hist,(i,0))
    stat=r@np.sign(v[v!=0])
    p=hist[abs(2*np.arange(len(hist))-sum(r))>=abs(stat)].sum()/hist.sum()
    sd=0. if np.ptp(v)==0 else v.std(ddof=1)
    delta=v.mean()
    margin=student.ppf(.975,n-1)*sd/np.sqrt(n) if sd else np.nan
    return dict(n=n,left_F1=100*x.mean(),right_F1=100*y.mean(),delta=delta,low=delta-margin,high=delta+margin,
       median=np.median(v),wins=sum(v>0),ties=sum(v==0),losses=sum(v<0),dz=delta/sd if sd else np.nan,
       wilcoxon=p,paired_t=2*student.sf(abs(delta)*np.sqrt(n)/sd,n-1) if sd else np.nan,
       sign=binomtest(sum(v>0),len(r)).pvalue if len(r) else 1.)
def check_t(result,x,y,atol):
    gap=np.round(100*np.asarray(x-y),9)
    if np.ptp(gap)==0:
        assert np.isnan(result)
    else:
        np.testing.assert_allclose(result,ttest_rel(gap,np.zeros_like(gap)).pvalue,atol=atol)

def verify_assignments(frame, level, affected):
    """Replay allocation and check reported influence against individual weights."""
    columns = [f'w{i}' for i in range(int(frame.k.max()))]
    count = 0
    for ds, runs in frame.groupby('dataset'):
        with np.load(f'data/final/{ds}.npz') as data:
            z = {name: data[name] for name in ('x', 'y')}
        for (seed, k, split, rate), rows in runs.groupby(['seed','k','split',level]):
            _, _, bad, digest = allocate(z, int(k), int(seed), split, int(rate))
            assert rows.allocation.eq(digest).all(), (ds, seed, k, split, rate)
            weighted = rows.loc[~rows.method.isin(['Reference','ReferenceM'])]
            weights = weighted[columns].to_numpy()
            assert np.isfinite(weights[:, :k]).all() and np.isnan(weights[:, k:]).all()
            if rate:
                np.testing.assert_allclose(weighted[affected], weights[:, bad].sum(1), atol=1e-6)
            else:
                assert weighted[affected].isna().all()
            count += 1
    print(f'Checked {count} {level} assignments and affected-client weights.')

def load(stage):
    d=pd.read_csv(R/'rounds.csv.gz')
    assert d.groupby(fields+['seed']).allocation.nunique().eq(1).all()
    assert not d.duplicated(fields+['seed','method','t']).any()
    assert d.groupby(fields+['method','t']).size().eq(24).all()
    assert d.groupby(fields+['method','seed']).size().eq(20).all()
    assert set(d.t)==set(range(1,21))
    check=np.testing.assert_allclose
    check(d.tn+d.fp,2048);check(d.fn+d.tp,2048)
    check(d.accuracy,(d.tp+d.tn)/4096)
    check(d.precision,d.tp/(d.tp+d.fp).clip(lower=1))
    check(d.recall,d.tp/2048);check(d.fpr,d.fp/2048)
    e=d.fp+d.fn
    check(d.macro,d.tn/(2*d.tn+e)+d.tp/(2*d.tp+e))
    f=d[~d.method.str.startswith('Reference')]
    w=f[[f'w{i}' for i in range(12)]]
    assert w.count(axis=1).eq(f.k).all() and w.fillna(0).min().min()>=-1e-8
    check(w.sum(axis=1),1,atol=2e-6)
    actual=w.sum(axis=1)**2/(f.k*w.pow(2).sum(axis=1))
    check(f.jain,actual,atol=1e-6)
    d.loc[f.index,"jain"]=actual
    return d
def analyze(stage,target,controls,abl):
    d=load(stage);dest=R/(stage+'_review');dest.mkdir(exist_ok=True)
    assert len(d)==24*2*20*(14*len(controls)+2*len(abl))
    avg=d.groupby(fields+['method','t'])[metrics].mean().reset_index()
    avg.to_csv(dest/'every_round.csv',index=False)
    avg[avg.t.isin([5,10,20])].to_csv(dest/'checkpoints.csv',index=False)
    final=d.query('t==20 and flip==1')
    overall=final[final.method.isin(controls)].groupby(['dataset','method'])[metrics].mean()*100
    overall.to_csv(dest/'overall_percent.csv')
    print(stage,overall.macro.unstack(0).round(4))
    rows=[]
    def add(fam,info,l,r,x,y):
        rows.append(dict(family=fam,**info,left=l,right=r,**paired(x,y)))
    for keys,g in d[d.t==20].groupby(fields):
        info=dict(zip(fields,keys))
        z=g.pivot(index='seed',columns='method',values='macro')
        for other in z:
            if other==target:continue
            fam='clean' if not keys[-1] else 'primary' if other in ['FedAvg','FedProx'] else 'ablation' if other in abl else 'other'
            add(fam,info,target,other,z[target],z[other])
    sub=d[(d.method==target)&(d.flip==1)]
    for var,lv,rv in [('t',20,5),('t',20,10),('b',8,2),('b',4,2),('k',12,6),('split','Skew','IID')]:
        keys=[s for s in fields if s!=var]
        for idx,g in (sub if var=='t' else sub[sub.t==20]).groupby(keys):
            z=g.pivot(index='seed',columns=var,values='macro')
            add({'t':'rounds','b':'noise','k':'clients','split':'partition'}[var],dict(zip(keys,idx)),str(lv),str(rv),z[lv],z[rv])
    z=final[final.method.isin(controls)].groupby(['seed','method']).macro.mean().unstack()
    for other in z:
        if other!=target:add('pooled',{},target,other,z[target],z[other])
    q=pd.DataFrame(rows)
    for v in ['wilcoxon','paired_t','sign']:
        q[v+'_holm']=q.groupby('family')[v].transform(holm)
        q[v+'_all']=holm(q[v])
    for name in ['holm','all']:
        q['both_'+name]=(q['wilcoxon_'+name]<.05)&(q['paired_t_'+name]<.05)
    assert sum(q.family=='primary')==48
    q.to_csv(dest/'tests.csv',index=False)
    print(q.groupby('family').agg(total=('delta','size'),positive=('delta',lambda v:sum(v>0)),both=('both_holm','sum')))
    print(q.query("family=='pooled'")[['right','delta','low','high','both_holm']])
if __name__=='__main__':
    analyze('final','Proposed',METHODS,REMOVED)
