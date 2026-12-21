from analyze import *
from extend import base,remove
from scipy.special import log_ndtr
from scipy.optimize import brentq
from itertools import product
import json
D=R/'final_review'
def accounting():
    # Dong, Roth and Su, Gaussian Differential Privacy, Corollary 2.13.
    def eps(rho,delta):
        mu=np.sqrt(2*rho)
        def residual(x):
            a=log_ndtr(mu/2-x/mu)
            b=x+log_ndtr(-mu/2-x/mu)
            return np.exp(a)*(-np.expm1(b-a))-delta
        upper=rho+2*np.sqrt(rho*np.log(1/delta))
        val=brentq(residual,0,upper)
        assert abs(residual(val))<delta*1e-6
        return val
    records=[]
    for k,b,t in product([6,12,24],[2,4,8],range(1,41)):
        if not ((k in (6,12) and t<=20) or (k in (6,24) and b==4)):continue
        rho=t/b**2
        records.append([k,b,t,12288//k,2*b*k/12288,rho,1e-6,rho+2*np.sqrt(rho*np.log(1e6)),eps(rho,1e-6),eps(rho,1e-8)])
    p=pd.DataFrame(records,columns='clients b round records gradient_sd rho delta epsilon GDP_eps_1e6 GDP_eps_1e8'.split())
    assert (p.groupby(['clients','b']).GDP_eps_1e6.diff().dropna()>0).all()
    assert (p.GDP_eps_1e8>p.GDP_eps_1e6).all()
    p.to_csv(D/'privacy.csv',index=False)
    print(p.query('clients==6 and round in [20,40]').to_string(index=False))
def verify():
    d=pd.read_csv(R/'extension.csv.gz')
    keys=['dataset','k','split','rate','t']
    assert len(d)==48*88*40
    verify_assignments(d, 'rate', 'affected')
    assert set(d.seed)==set(range(7101,7125))
    assert not d.duplicated(keys+['seed','method']).any()
    assert d.groupby(keys+['seed']).allocation.nunique().eq(1).all()
    assert d.groupby(keys+['method']).size().eq(24).all()
    assert set(d.t)==set(range(1,41))
    assert ((d.tn+d.fp==1024)&(d.fn+d.tp==1024)).all()
    w=d[[f'w{i}' for i in range(24)]]
    assert w.count(axis=1).eq(d.k).all() and w.min().min()>=0
    np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-6)
    np.testing.assert_allclose(d.jain,1/(d.k*w.pow(2).sum(axis=1)),atol=1e-6)
    np.testing.assert_allclose(d[d.method=='F_Uniform'].jain,1,atol=1e-6)
    assert d[d.method=='Proposed'].jain.min()>=.7-1e-6
    for ds in ('NB','CIC'):
        z,t,v,u=[np.load('data/final/'+s+ds+'.npz') for s in ['','tune','probe','strict']]
        arr=np.concatenate([z['x'],z['test'],z['ref'],t['x'],t['val'],v['x'],u['test']])
        ids=np.r_[z['train_id'],z['test_id'],z['ref_id'],t['train_id'],t['val_id'],v['probe_id'],u['test_id']]
        assert len(ids)==len(np.unique(ids))==len(arr)
        assert pd.util.hash_pandas_object(pd.DataFrame(arr+0.),index=False).is_unique
        if ds=='NB':assert set(u['test_id']//22000+1)=={2,3}
        assert np.bincount(u['ty']).tolist()==[1024,1024]
    d['accuracy']=(d.tp+d.tn)/2048
    d['precision']=d.tp/(d.tp+d.fp).clip(lower=1)
    d['recall']=d.tp/1024
    d['fpr']=d.fp/1024
    d['macro']=d.tp/(2*d.tp+d.fp+d.fn)+d.tn/(2*d.tn+d.fp+d.fn)
    met=['accuracy','precision','recall','macro','fpr','jain','affected']
    d.groupby(keys+['method'])[met].mean().to_csv(D/'stress_metrics.csv')
    f=d[d.t==40]
    s=f[f.method.isin(base)].groupby(['dataset','rate','method'])[met].mean()
    s.to_csv(D/'stress_summary.csv')
    rows=[]
    for condition,g in d[d.t.isin([20,40])].groupby(keys):
        z=g.pivot(index='seed',columns='method',values='macro')
        assert set(z)==set(base+(remove if condition[1]==24 and condition[3]==60 else []))
        for m in z:
            if m!='Proposed':rows.append(dict(zip(keys,condition),baseline=m,**paired(z.Proposed,z[m])))
    q=pd.DataFrame(rows)
    assert len(q)==288
    for name in ['paired_t','wilcoxon','sign']:q[name+'_holm']=holm(q[name])
    q['both']=(q.paired_t_holm<.05)&(q.wilcoxon_holm<.05)
    q.to_csv(D/'stress_tests.csv',index=False)
    z=f.groupby(['seed','method']).macro.mean().unstack()
    p=paired(z.Proposed,z.F_Uniform)
    check_t(p['paired_t'],z.Proposed,z.F_Uniform,1e-9)
    pd.DataFrame([p]).to_csv(D/'weighting.csv',index=False)
    print('Primary',p)
    print(s.macro.unstack().round(5))
    r=q[q.t==40].copy()
    r['positive']=r.delta>0
    r['gain']=r.positive&r.both
    r['loss']=~r.positive&r.both
    print(r.groupby('baseline').agg({'delta':'mean','positive':'sum','gain':'sum','loss':'sum'}))
    # Secondary pooled contrasts use one difference per seed.
    aux=[]
    a=d[d.method=='Proposed']
    for ds in ['NB','CIC']:
        b=a[a.dataset==ds]
        for v,l,r in [('t',40,20),('k',24,6),('rate',60,0),('split','Skew','IID')]:
            h=b if v=='t' else b[b.t==40]
            m=h.groupby(['seed',v]).macro.mean().unstack()
            aux.append(dict(dataset=ds,variable=v,left=l,right=r,**paired(m[l],m[r])))
    aux=pd.DataFrame(aux)
    for col in ['paired_t','wilcoxon']:aux[col+'_holm']=holm(aux[col])
    aux.to_csv(D/'scale.csv',index=False)
    print(aux[['dataset','variable','delta','paired_t_holm','wilcoxon_holm']])
    print('Extension checks passed')
if __name__=='__main__':
    accounting()
    verify()
