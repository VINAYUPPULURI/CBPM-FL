"""Matched private simulations. No model, score vector or noise seed is exported."""
import sys, secrets, hashlib
from concurrent.futures import ProcessPoolExecutor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from train import OUT, np, pd, torch, F, IDSModel, Path
from extension import forward
DEST=OUT/'matched'
DATA=('nb','cic')
SEEDS=range(1101,1113)
METHODS=('FedAvg','FedProx','AQA')
REMOVALS=('NoR','NoA','NoC')
def pools(cache,d):
    with np.load(cache/(d+'.npz')) as z:
        x=z['x']
        y=z['y' if d=='cic' else 'label'].astype(int)
        rng=np.random.default_rng(314159)
        if d=='cic':
            ref=z['ref']
            groups=[z[key] for key in ('a','b')]
        else:
            groups=[rng.permutation(np.flatnonzero(y==c)) for c in (0,1)]
            r=256
            ref=np.concatenate([g[:r] for g in groups])
            groups=[g[r:] for g in groups]
            x=StandardScaler().fit(x[ref]).transform(x).astype('f')
    # Distinct inputs may collide after float32 scaling. Exclude all such candidates.
    h=pd.util.hash_pandas_object(pd.DataFrame(x+0.),index=False)
    keep=~h.duplicated(keep=False).to_numpy()
    assert h.iloc[ref].is_unique
    print(d,'excluded after scaling',sum((~keep[g]).sum() for g in groups),flush=True)
    groups=[g[keep[g]] for g in groups]
    # Freeze roles before any optimizer sees a row. Probe negatives are separate from IDS tests.
    n=1536
    size=1024
    test=np.concatenate([g[:size] for g in groups])
    probe=np.concatenate([g[size:size+n] for g in groups])
    train=[g[size+n:] for g in groups]
    assert min(map(len,train))>=n
    return x,y,ref,test,probe,train,n

def allocate(source,seed,k,skew):
    x,y,ref,test,probe,groups,n=source
    rng=np.random.default_rng(seed)
    a,b=[rng.choice(g,n,replace=False) for g in groups]
    width=2*n//k
    if skew:
        # Matched label skew. Half the clients have 25% attacks, half 75%.
        cuts=np.cumsum([width//4]*(k//2)+[3*width//4]*(k//2))[:-1]
        t=np.stack([np.r_[u,v] for u,v in zip(np.split(a,width*np.arange(1,k)-cuts),np.split(b,cuts))])
        t=t[rng.permutation(k)]
    else:
        t=rng.permutation(np.r_[a,b]).reshape(k,width)
    ix=np.r_[ref,test,probe,t.ravel()]
    assert np.unique(ix).size==len(ix) and np.isfinite(x[ix]).all()
    assert pd.util.hash_pandas_object(pd.DataFrame(x[ix]+0.),index=False).is_unique
    digest=hashlib.sha256(np.sort(t.ravel()).astype('<i8').tobytes()).hexdigest()
    labels=y[t].copy()
    flip=np.random.default_rng([seed,k,45])
    for i in flip.choice(k,k//3,replace=False):
        j=flip.choice(width,round(.6*width),replace=False)
        labels[i,j]=1-labels[i,j]
    return tuple(torch.from_numpy(v) for v in (x[t],labels,x[test],y[test],x[t.ravel()],y[t.ravel()],x[probe],y[probe])),digest

def gradients(p,x,y,importance=None):
    def affine(i,x):return x@p[i].transpose(1,2)+p[i+1][:,None]
    a=affine(0,x).relu()
    b=affine(2,a).relu()
    r=affine(4,b).softmax(2)-F.one_hot(y,2)
    if importance is not None:r*=importance[:,:,None]
    v=(r@p[4])*(b>0)
    u=(v@p[2])*(a>0)
    layers=((x,u),(a,v),(b,r))
    norm2=sum((1+h.square().sum(2))*e.square().sum(2) for h,e in layers)
    scale=norm2.clamp_min(1).rsqrt()[:,:,None]/y.shape[1]
    return [g for h,e in layers for g in ((e*scale).transpose(1,2)@h,(e*scale).sum(1))]

EXTRA=('Align','Balanced','BalancedAvg','EqualMix','LossOnly','Distance','Reference','LossGate')
SERVER=('FedAvg','FedProx','Reference','LossGate','Distance','BalancedAvg')
def transmit(base,x,y,method,sigma,gen):
    if sigma not in (4,6,8) or gen is None or method not in METHODS+REMOVALS+EXTRA:
        raise ValueError("Expected a supported protected simulation and a noise generator")
    return _simulate_local(base,x,y,method,sigma,gen)

def _simulate_local(base,x,y,method,sigma,gen):
    k,n=y.shape
    quality=method not in SERVER
    balanced=method in ('Balanced','BalancedAvg')
    mult=sigma*np.sqrt((5+int(quality)+int(balanced))/5)
    importance=None
    if balanced:
        # One noisy proportion, conditional on fixed public client sizes.
        prop=(y.float().mean(1)+torch.randn(k,generator=gen)*mult/n).clamp(.1,.9)
        importance=.5/torch.where(y.bool(),prop[:,None],1-prop[:,None])
    p=[v.repeat(k,*([1]*v.ndim)) for v in base]
    opt=torch.optim.Adam(p,lr=.001)
    for _ in range(5):
        for param,old,g in zip(p,base,gradients(p,x,y,importance)):
            g.add_(torch.randn(g.shape,generator=gen),alpha=2*mult/n)
            if method=='FedProx':g.add_(param-old,alpha=.01)
            param.grad=g
        opt.step()
    if not quality:return p,None
    z=forward(p,x)
    loss=F.cross_entropy(z.transpose(1,2),y,reduction='none').clamp_max(5)/5
    obs=torch.stack([loss,(z.argmax(2)==y).float(),z.softmax(2).amax(2)],2)
    if balanced:obs=obs*importance[:,:,None]/5
    q=obs.mean(1)
    q.add_(torch.randn(q.shape,generator=gen),alpha=np.sqrt(3)*mult/n)
    if balanced:
        return p,((5*q).clamp(0,1),torch.minimum(prop,1-prop))
    return p,q.clamp(0,1)

def combine(p,q,method):
    k=len(p[0])
    if q is None:w=torch.ones(k)/k
    else:
        l,a,c=q.T
        r=1/(5*l+1e-8)
        s=.4*(r/r.max())*(method!='NoR')+.4*a*(method!='NoA')+.2*c*(method!='NoC')
        w=s/s.sum() if s.sum()>0 else torch.ones(k)/k
    assert torch.isfinite(w).all() and w.min()>=0 and abs(w.sum()-1)<1e-5
    return [(w@v.flatten(1)).view_as(v[0]) for v in p],w

def evaluate(base,data,endpoint):
    _,_,xt,yt,xm,ym,xh,yh=data
    score=forward(base,xt).softmax(1)[:,1].numpy()
    y=yt.numpy()
    tn,fp,fn,tp=np.bincount(2*y+(score>.5),minlength=4)
    pr=tp/max(1,tp+fp)
    rec=tp/(tp+fn)
    fpr=fp/(fp+tn)
    out=dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=pr,recall=rec,fpr=fpr,
             accuracy=(tp+tn)/len(y),macro=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))
    if endpoint:
        out['ap']=average_precision_score(y,score)
        losses=[-F.cross_entropy(forward(base,x),y,reduction='none').numpy() for x,y in ((xm,ym),(xh,yh))]
        out['membership_auc']=roc_auc_score(np.repeat([1,0],len(ym)),np.concatenate(losses))
    return out

def run(job):
    d,seed=job
    source=CACHE[d]
    torch.manual_seed(seed)
    net=IDSModel()
    net.network[0]=torch.nn.Linear(source[0].shape[1],64)
    init=[v.detach() for v in net.parameters()]
    rows=[]
    for k in (6,):
        for partition in ('iid','skew'):
            data,digest=allocate(source,seed,k,partition=='skew')
            for sigma in (4,8):
                ablate=d=='nb' and k==6 and partition=='skew' and sigma==4
                for method in METHODS+(REMOVALS if ablate else ()):
                    base=init
                    gen=torch.Generator().manual_seed(secrets.randbits(63))
                    for t in range(1,11):
                        base,w=combine(*transmit(base,*data[:2],method,sigma,gen),method)
                        rows.append(dict(dataset=d,seed=seed,clients=k,partition=partition,sigma=sigma,
                            method=method,round=t,train_hash=digest,jain=1/(k*float(w.double()@w.double())),
                            **evaluate(base,data,t==10)))
    return pd.DataFrame(rows)

def setup(root):
    global CACHE
    CACHE={d:pools(root,d) for d in DATA}

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    jobs=[(d,s) for d in DATA for s in SEEDS]
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=setup,initargs=(Path(sys.argv[1]),)) as pool:
        frames=[]
        for job,frame in zip(jobs,pool.map(run,jobs)):
            frames.append(frame)
            print(job,len(frame),flush=True)
    pd.concat(frames).to_csv(DEST/'rounds.csv',index=False)
