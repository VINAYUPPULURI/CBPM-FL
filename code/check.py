from analyze import *
from scipy.stats import rankdata
import json,hashlib
from itertools import product
def verify():
    papers=json.loads(Path('Literature Survey Reference Papers/checksums.json').read_text())
    assert len(papers)==13
    for name,digest in papers.items():
        assert hashlib.sha256((Path('Literature Survey Reference Papers')/name).read_bytes()).hexdigest()==digest
    for ds in ('NB','CIC'):
        with np.load('data/final/'+ds+'.npz') as z,np.load('data/final/tune'+ds+'.npz') as t,np.load('data/final/probe'+ds+'.npz') as p:
            ids=np.r_[z['train_id'],z['ref_id'],z['test_id'],t['train_id'],t['val_id'],p['probe_id']]
            assert len(np.unique(ids))==len(ids)
            if ds=='NB':
                assert set(z['test_id']//22000+1)=={2,3}
                assert not np.isin(np.setdiff1d(ids,z['test_id'])//22000+1,[2,3]).any()
            xx=np.concatenate([z['x'],z['ref'],z['test'],t['x'],t['val'],p['x']])
            assert pd.util.hash_pandas_object(pd.DataFrame(xx+0),index=False).is_unique
            assert np.allclose(t['ref'],z['ref'])
            assert np.linalg.norm(xx.astype(float),axis=1).max()<1.000001
            for k in [6,12]:
                for seed in range(6101,6125):
                    for part in ('IID','Skew'):
                        x,y,bad,_=allocate(z,k,seed,part,False)
                        x2,y2,bad2,_=allocate(z,k,seed,part,True)
                        assert np.array_equal(x,x2) and np.array_equal(bad,bad2)
                        assert np.sum(y!=y2)==round(.6*len(y[0]))*(k//3)
                        if part=='Skew':assert set(y.mean(1))=={.25,.75}
            # Numerical check of the analytic gradient, a single observation.
            r=z['x'][0].astype(float);w=np.ones(len(r))*.02
            loss=lambda v: np.logaddexp(0,(1-2*z['y'][0])*(v@r))
            step=np.eye(len(r))*1e-6
            approx=np.array([(loss(w+v)-loss(w-v))/2e-6 for v in step])
            np.testing.assert_allclose(approx,(expit(w@r)-z['y'][0])*r,atol=1e-8)
    a=pd.read_csv('results/validation.csv')
    assert len(a)==256
    assert list(a.groupby(['history','penalty','momentum']).macro.mean().idxmax())==selected()
    d=load('final')
    assert set(d.seed)==set(range(6101,6125))
    assert d[d.method=='Proposed'].jain.min()>=.7-1e-6
    rows=[]
    for idx,x in d[d.membership_auc.notna()].groupby(fields+['method']):
        v=x.set_index('seed').membership_auc
        assert v.between(0,1).all()
        res=paired(v/100,(v*0+.5)/100)
        res['AUC']=res.pop('left_F1');res['chance']=res.pop('right_F1')
        rows.append(dict(zip(fields+['method'],idx))|res)
    q=pd.DataFrame(rows)
    assert len(q)==84
    for key in ['wilcoxon','paired_t','sign']:q[key+'_holm']=holm(q[key])
    q.to_csv(R/'final_review/membership.csv',index=False)
    print('Membership',q.groupby('method').AUC.mean(),sum((q.wilcoxon_holm<.05)&(q.paired_t_holm<.05)))
    # Independent enumeration on a subset of pairs for exact rank test, plus scipy t check.
    tests=pd.read_csv(R/'final_review/tests.csv')
    for v in tests[tests.family=='primary'].itertuples():
        c=d[(d.dataset==v.dataset)&(d.k==v.k)&(d.b==v.b)&(d.split==v.split)&(d.t==20)&(d.flip==1)]
        z=c.pivot(index='seed',columns='method',values='macro')
        gap=(100*(z[v.left]-z[v.right])).round(9)
        if gap.std()>0:np.testing.assert_allclose(ttest_rel(gap,0*gap).pvalue,v.paired_t,atol=1e-10)
        nz=gap[gap!=0]
        rank=rankdata(abs(nz));stat=abs(np.sign(nz)@rank)
        def sums(r):
            a=np.array([0.])
            for h in r:a=np.r_[a+h,a-h]
            return a
        a=sums(rank[:12]);b=np.sort(sums(rank[12:]))
        prob=1. if stat==0 else np.sum(np.searchsorted(b,-stat-a,side='right')+len(b)-np.searchsorted(b,stat-a,side='left'))/(len(a)*len(b))
        np.testing.assert_allclose(prob,v.wilcoxon,atol=1e-12)
    print('All split, allocation, numerical gradient, fairness, metric and 48 primary paired-test checks passed.')
if __name__=='__main__':verify()
