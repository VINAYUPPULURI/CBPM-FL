"""Recreate the AQA Table VI assignments and evaluate the locked new rule."""
from analyze import *
import sys,subprocess,tempfile,secrets
from itertools import product
D=R/'final_review'
legacy=Path('results/comparison/selected_runs.csv')
rules=['FedAvg','FedProx','FedDyn','FedAvgM','FedVal','FLTrust','Zeno','LSHFed','FedHybrid','F_Uniform','Proposed']
def rebuild(path):
    def call(script,*args):
        subprocess.run([sys.executable,script,*args],cwd='.',check=True)
    call('code/benchmark/prepare_sites.py','DATASET/N-BaIoT',path)
    assert (path/'sources.json').read_bytes()==Path('results/main/site_sources.json').read_bytes()
    call('code/benchmark/cic_prepare.py','DATASET/CICIoT2023/train.parquet',path)
    call('code/table_inputs.py',path)
from panels import read_panels,pack
def evaluate():
    rows=[]
    for (arm,ds,seed,part),z in read_panels():
        ref=np.tanh(z['ref']/2)
        center=np.abs(ref).mean(0)
        def features(v):
            a=np.tanh(v/2)
            a=np.concatenate([a,np.abs(a)-center,np.ones((*a.shape[:-1],1),'f')],axis=-1)
            return a/np.linalg.norm(a,axis=-1,keepdims=True)
        X,x,xt=map(features,[z['ref'],z['x'],z['test']])
        allrows=np.vstack([X,x.reshape(-1,X.shape[1]),xt])
        assert np.isfinite(allrows).all() and np.linalg.norm(allrows,axis=1).max()<1.000001
        assert pd.util.hash_pandas_object(pd.DataFrame(allrows+0.),index=False).is_unique
        assert z['y'].shape==(6,512)
        bad=np.random.default_rng([seed,6,45]).choice(6,2,replace=False)
        for b,key in product([0,4],rules):
            rng=np.random.default_rng(secrets.randbits(128) if b else seed)
            for t,w,a,_,_,_ in assigned(key,X,z['ry'].astype('f'),x,z['y'].astype('f'),bad,str(z['digest']),seed,b,rng,10,True):pass
            tn,fp,fn,tp=np.bincount(2*z['ty']+(xt@w>0),minlength=4)
            rows.append(dict(arm=arm,dataset=ds,seed=seed,partition=part,train_hash=str(z['digest']),method=key,tn=tn,fp=fp,fn=fn,tp=tp,b=b,source='shared'))
    d=pd.DataFrame(rows)
    assert len(d)==2112
    d.to_csv(R/'table_vi_runs.csv',index=False)
if __name__=='__main__' and '--prepare' in sys.argv:
    with tempfile.TemporaryDirectory() as path:
        rebuild(Path(path));pack(Path(path))
    sys.exit(0)
if __name__=='__main__' and '--run' in sys.argv:
    evaluate()

cols=['nb_iid','nb_skew','cic_iid','cic_skew']
def summarize():
    fresh=pd.read_csv(R/'table_vi_runs.csv')
    old=pd.read_csv(legacy)
    assert len(fresh)==2112 and len(old)==432
    keys=['arm','dataset','partition','seed']
    for frame in (old,fresh):
        assert (frame.tn+frame.fp==1024).all() and (frame.tp+frame.fn==1024).all()
        e=frame.fn+frame.fp
        f=frame.tp/(2*frame.tp+e)+frame.tn/(2*frame.tn+e)
        if 'macro' in frame:np.testing.assert_allclose(f,frame.macro,atol=1e-10)
        frame['macro']=f
    old['method']=old.method.map({'R13':'LSHFed','R15':'FL-CNN','R16':'MLP (5, 2)','AQA':'AQA-FL','FedAvg':'FedAvg','FedProx':'FedProx'})
    old['b']=0
    assert pd.concat([old,fresh]).groupby(keys).train_hash.nunique().eq(1).all()
    tables=[];tests=[]
    for panel in ['Original Table VI','Shared offline','Shared private']:
        for arm in ['offline','holdout']:
            data=pd.concat([old,fresh.query("method=='Proposed' and b==0")]) if panel=='Original Table VI' else fresh[fresh.b==(4 if panel=='Shared private' else 0)]
            data=data[data.arm==arm].copy()
            data['cell']=data.dataset+'_'+data.partition
            g=data.pivot(index=['cell','seed'],columns='method',values='macro')
            assert g.shape[0]==48 and not g.isna().any().any()
            avg=100*g.groupby(level=0).mean().loc[cols]
            methods=(['FedAvg','FedProx']+(['LSHFed','FL-CNN','MLP (5, 2)'] if arm=='offline' else [])+['AQA-FL','Proposed']) if panel=='Original Table VI' else rules
            assert set(methods)==set(g.columns)
            for m in methods:
                tables.append(dict(panel=panel,arm=arm,method=m,**avg[m].to_dict(),mean=avg[m].mean()))
                if m=='Proposed':continue
                for cell in cols+['mean']:
                    h=g.loc[cell] if cell!='mean' else g.groupby(level='seed').mean()
                    res=paired(h.Proposed,h[m],12)
                    np.testing.assert_allclose(res['paired_t'],ttest_rel(h.Proposed,h[m]).pvalue,atol=1e-7)
                    tests.append(dict(panel=panel,arm=arm,baseline=m,cell=cell,**res))
    a=pd.DataFrame(tables);q=pd.DataFrame(tests)
    assert len(q)==245
    for v in ['paired_t','wilcoxon']:
        q[v+'_holm']=q.groupby('panel')[v].transform(holm)
        q[v+'_all']=holm(q[v])
    q['both']=(q.paired_t_holm<.05)&(q.wilcoxon_holm<.05)
    q.to_csv(D/'table_vi_tests.csv',index=False)
    a.to_csv(D/'table_vi.csv',index=False)
    print(a.iloc[:11].round(3).to_string(index=False))
    print(q.query("cell=='mean' and baseline in ['AQA-FL','FedAvg','FedDyn','F_Uniform']")[['panel','arm','baseline','delta','low','high','both']].round(3).to_string(index=False))
if __name__=='__main__':summarize()
