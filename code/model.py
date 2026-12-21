import numpy as np
from scipy.special import expit,softmax
from scipy.stats import rankdata
import hashlib
from numbers import Real
LR=1.5
STEPS=2
def allocate(z,k,seed,split,flip):
    """Legacy 1/True selects the main 60% experiment. Other rates are percentages."""
    if not isinstance(flip, (Real, np.bool_)) or not 0 <= flip <= 100:
        raise ValueError("Corruption rate must be a number between 0 and 100")
    flip = float(flip)
    if split not in ('IID', 'Skew'):
        raise ValueError(f'Unknown allocation: {split}')
    if k < 2 or len(z['y']) % k or (split == 'Skew' and (k % 2 or (len(z['y']) // k) % 4)):
        raise ValueError('Cannot allocate all records with the requested split')
    rng=np.random.default_rng([seed,k,27])
    n=len(z['y'])//k
    ids=np.arange(n*k)
    if split=='IID':ix=rng.permutation(ids).reshape(k,n)
    else:
        a,b=[rng.permutation(ids[z['y']==c]) for c in (0,1)]
        sizes=np.repeat([n//4,3*n//4],k//2)
        ia=np.split(a,np.cumsum(n-sizes)[:-1]);ib=np.split(b,np.cumsum(sizes)[:-1])
        ix=np.stack([np.r_[i,j] for i,j in zip(ia,ib)])[rng.permutation(k)]
    assert np.array_equal(np.sort(ix.ravel()),ids)
    rng=np.random.default_rng([seed,k,99])
    bad=rng.choice(k,k//3,replace=False)
    y=z['y'][ix].astype('f')
    if flip:
        for i in bad:
            j=rng.choice(n,round(n*.6),replace=False) if flip==1 else rng.permutation(n)[:round(n*flip/100)]
            y[i,j]=1-y[i,j]
    return z['x'][ix],y,bad,hashlib.sha256(ix.tobytes()+y.tobytes()).hexdigest()
def normalize(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def refstats(w,X,y):
    u=X@w
    loss=np.logaddexp(0,(1-2*y)*u)
    grad=(y-expit(u))[:,None]*X
    return grad.reshape(2,-1,len(w)).mean(1),loss.reshape(2,-1).mean(1)
def _check_plane_key(key):
    if isinstance(key, str):
        if key in ('Plane', 'Plane-M', 'Proposed') or key in REMOVED:
            return
        if key.startswith('Tune:'):
            params = tuple(map(float, key.split(':')[1:]))
            if len(params) == 3 and np.isfinite(params).all():
                return
    raise ValueError(f"Unknown method or invalid tuning parameters: {key!r}")

def plane(d,g,l,st,noise,key):
    _check_plane_key(key)
    final=key.startswith('F_') or key.startswith('Tune:') or key=='Proposed'
    penalty=0.;momentum=.9;histcoef=1.
    if final:
        if key.startswith('Tune:'):
            histcoef,penalty,momentum=map(float,key.split(':')[1:])
        else:
            histcoef,penalty,momentum=selected()
        key='M_'+key.removeprefix('F_')

    revised=key=='Plane-M' or key.startswith('M_')
    if revised:key=key.removeprefix('M_')
    k,p=d.shape
    unit=normalize(g.mean(0))
    progress=None if key=="NoProgress" else d@unit
    rescue=(d@normalize(g[l.argmax()]))*abs(l[1]-l[0])/max(l.sum(),1e-12)
    history=st.get('hist',np.zeros(k))
    beta={'SlowHistory':.9,'FastHistory':.25}.get(key,.7)
    if progress is not None:
        st['hist']=beta*history+(1-beta)*progress
    a={'HalfRescue':.5,'DoubleRescue':2.,'NoRescue':0.}.get(key,1.)
    h={'HalfHistory':.5,'DoubleHistory':2.,'NoHistory':0.}.get(key,1.)
    h*=histcoef
    # Joint ablation removes the progress term, its history and its variance gate.
    score=a*rescue if progress is None else progress+a*rescue+h*history
    scale=max(score.std(),noise,1e-8) if key!='FixedScale' else .1
    prob=softmax((score-score.mean())/scale)
    if final and key not in ('NoBalance','Uniform'):
        skew=d@normalize(g[1]-g[0])
        skew=skew/max(np.sqrt(np.mean(skew**2)),noise,1e-8)
        # Unique zero of u - lambda E_softmax(score/scale - u*skew)[skew].
        lo,hi=penalty*min(skew),penalty*max(skew)
        for _ in range(16):
            mid=(lo+hi)/2
            prob=softmax(score/scale-mid*skew)
            if mid>penalty*(prob@skew):hi=mid
            else:lo=mid
    dev=prob-1/k
    factor=min(1,np.sqrt((1/.70-1)/max(k*(dev@dev),1e-20)))
    weights=1/k+dev*(1 if key=='NoFloor' else factor)
    if revised and key!='NoGate' and progress is not None:
        signal=max(0.,1-noise**2/max(progress.var(ddof=1),1e-20))
        weights=1/k+signal*(weights-1/k)
    if key=='Uniform' :weights=np.ones(k)/k
    delta=weights@d
    # Project to the span of the two reference gradients with a rank check.
    _,s,u=np.linalg.svd(g,full_matrices=False)
    u=u[s>1e-7]
    if revised:
        if key=='NoMomentum':return delta,weights,1.
        velocity=st.get('mom',np.zeros_like(delta))
        along=(velocity@u.T)@u
        orth=velocity-along
        var=st.get('var',0.)
        retain=max(0.,1-(p-len(u))*var/max(orth@orth,1e-20)) if key!='NoShrink' else 1.
        st['mom']=delta+momentum*(along+retain*orth)
        st['var']=noise**2*(weights@weights)+(momentum*retain)**2*var
        return st['mom'],weights,retain
    par=(delta@u.T)@u
    res=delta-par
    energy=(p-len(u))*noise**2*(weights@weights)
    retain=max(0.,1-energy/max(res@res,1e-20)) if key!='NoShrink' else 1.
    return par+retain*res,weights,retain
def update(key,w,d,st,X,Y,noise,t):
    k=len(d);a=np.full(k,1/k)
    if key in ('FedAvg','FedProx'):return d.mean(0),a,1.
    if key=='FedDyn':
        st['dual']-=.05*d
        return d.mean(0)-st['dual'].mean(0)/.05,a,1.
    if key in ('FedAvgM','MatchedM'):
        alpha=.9 if key=='FedAvgM' else selected()[2]
        st['velocity']=alpha*st.get('velocity',0)+d.mean(0)
        return st['velocity'],a,1.
    if key=='FedHybrid':a=softmax(-np.linalg.norm(d-d.mean(0),axis=1))
    elif key=='LSHFed':
        projections=st['lsh']
        # Bootstrap with the consensus delta. Later rounds use the last aggregate.
        previous=st.get('last',d.mean(0))
        dist=((d@projections>0)!=(previous@projections>0)).sum(1)
        # Select half the client mass by Hamming distance. At the cutoff
        # distribute remaining mass equally among ties, independent of row order.
        quota=k//2
        cutoff=np.partition(dist,quota-1)[quota-1]
        close=dist<cutoff
        tied=dist==cutoff
        a=close.astype(float)
        a[tied]=(quota-close.sum())/tied.sum()
        a/=quota
        st['last']=a@d
    elif key=='Zeno':
        losses=np.logaddexp(0,(X@(w+d).T)*(1-2*Y[:,None])).mean(0)
        a*=0;a[np.argsort(losses+.001*(d*d).sum(1))[:k-k//3]]=1/(k-k//3)
    elif key in ('FedVal','FedValC1'):
        loss=np.logaddexp(0,(X@(w+d).T)*(1-2*Y[:,None])).reshape(2,-1,k)
        by=loss.mean(1);avg=by.mean(1)
        mad=abs(loss-avg[:,None,None]).mean((1,2)).clip(1e-8)
        s=st.get('exponent',3.)
        grid=np.clip(s+np.array([0,.5,-.5,-5,5]),0,20)
        coeff=np.maximum(1,(avg/avg.mean())**grid[:,None])
        scores=((6 if key=='FedVal' else 2)+coeff@((avg[:,None]-by)/mad[:,None])).clip(0)
        cand=scores/scores.sum(1,keepdims=True).clip(1e-12)
        best=np.logaddexp(0,(X@(w+cand@d).T)*(1-2*Y[:,None])).mean(0).argmin()
        a=cand[best];st['exponent']=grid[best]
    elif key=='FLTrust':
        root=w.copy()
        for _ in range(STEPS):root+=LR*(Y-expit(X@root))@X/len(Y)
        r=root-w
        trust=(normalize(d)@normalize(r)).clip(0)
        if trust.sum()==0:return np.zeros_like(w),a,1.
        a=trust/trust.sum()
        return (a@normalize(d))*np.linalg.norm(r),a,1.
    else:
        _check_plane_key(key)
        return plane(d,*refstats(w,X,Y),st,noise,key)
    return a@d,a,1.
def run(key,z,k,seed,split,flip,b,rng,rounds=20):
    X,Y=z['ref'],z['ry'].astype('f')
    x,y,bad,digest=allocate(z,k,seed,split,flip)
    yield from assigned(key,X,Y,x,y,bad,digest,seed,b,rng,rounds,flip)

def assigned(key,X,Y,x,y,bad,digest,seed,b,rng,rounds,flip):
    if key not in METHODS and key not in ('MatchedM', 'FedValC1'):
        _check_plane_key(key)
    k=len(x)
    assert len(Y)%2==0 and np.all(Y[:len(Y)//2]==0) and np.all(Y[len(Y)//2:]==1)
    n,p=x.shape[1:]
    w=np.random.default_rng(seed).normal(0,.001,p).astype('f')
    st={'dual':np.zeros((k,p),'f'),'lsh':np.random.default_rng(42).normal(size=(p,16))}
    sd=2*b/n
    for t in range(1,rounds+1):
        if key in ('Reference','ReferenceM'):
            old=w.copy()
            for _ in range(STEPS):w+=LR*(Y-expit(X@w))@X/len(Y)
            if key=='ReferenceM':
                st['rv']=.9*st.get('rv',0)+(w-old)
                w=old+st['rv']
            yield t,w.copy(),None,None,None,digest
            continue
        v=np.tile(w,(k,1))
        for _ in range(STEPS):
            err=expit((x@v[:,:,None])[:,:,0])-y
            grad=(err[:,None,:]@x)[:,0,:]/n
            # Unit-norm inputs bound each logistic gradient by 1; noise precedes upload.
            grad+=rng.standard_normal(grad.shape,dtype='f')*sd
            if key=='FedProx':grad+=.05*(v-w)
            if key=='FedDyn':grad+=.05*(v-w)-st['dual']
            if key=='FedHybrid':grad/=1+np.linalg.norm(grad,axis=1,keepdims=True)
            v-=LR*grad
        step,a,retain=update(key,w,v-w,st,X,Y,LR*np.sqrt(STEPS)*sd,t)
        assert np.isfinite(step).all() and np.isclose(a.sum(),1) and a.min()>=-1e-8
        w+=step
        yield t,w.copy(),a,a[bad].sum() if flip else None,retain,digest

CONTROLS=['Plane','FedAvg','FedProx','FedDyn','FLTrust','Zeno','LSHFed','FedHybrid','Reference','FedAvgM','FedVal','Plane-M','ReferenceM']
from functools import lru_cache
import json
METHODS=CONTROLS+['Proposed']
REMOVED=['F_'+s for s in ('NoProgress','NoRescue','NoHistory','NoBalance','NoGate','NoFloor','NoMomentum','NoShrink','Uniform','HalfRescue','DoubleRescue','HalfHistory','DoubleHistory')]
@lru_cache(None)
def selected():
    with open('results/locked.json') as f:return json.load(f)['parameters']
