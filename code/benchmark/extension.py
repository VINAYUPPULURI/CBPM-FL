"""Paired extension studies. Pass cache directory and worker count."""
from train import OUT, torch, F, IDSModel, np, pd, Path
from concurrent.futures import ProcessPoolExecutor
import sys
SEEDS=range(921,941)
def panel(z,k,seed):
    rng=np.random.default_rng(seed)
    x,y=torch.from_numpy(z['x']),torch.from_numpy(z['y']).long()
    pools=[z['a'],z['b']]
    e=np.concatenate([p[:2048] for p in pools])
    t=np.hstack([rng.choice(p[2048:],(k,64),replace=False) for p in pools])
    return x[t],y[t],x[e],y[e]

def forward(params,x):
    for i in (0,2,4):
        x=x@params[i].transpose(-1,-2)+params[i+1].unsqueeze(-2)
        if i<4:x=x.relu()
    return x

def local(base,x,y,method):
    k,n=y.shape
    params=[v.repeat(k,*([1]*v.ndim)).requires_grad_() for v in base]
    opt=torch.optim.Adam(params,lr=.001)
    for _ in range(5):
        opt.zero_grad()
        loss=F.cross_entropy(forward(params,x).transpose(1,2),y,reduction='none')
        loss.mean(1).sum().backward()
        if method=='FedProx':
            for v,b in zip(params,base):
                v.grad.add_(v.detach()-b,alpha=.01)
        if method in ('FedHybrid','HybridClean'):
            with torch.no_grad():
                norms=sum(p.grad.flatten(1).square().sum(1) for p in params).sqrt()
                for p in params:
                    p.sub_(p.grad*(.001/(1+norms)).view(k,*([1]*(p.ndim-1))))
        else:opt.step()
    return [p.detach() for p in params]

def aggregate(base,params,x,y,method,noise):
    k,n=y.shape
    coef=torch.tensor([.4,.4,.2])
    if method in ('FedAvg','FedProx'):w=torch.ones(k)/k
    elif method in ('FedHybrid','HybridClean'):
        dist=sum((p-v).flatten(1).square().sum(1) for p,v in zip(params,base)).sqrt()
        w=(-dist).softmax(0)
    else:
        logits=forward(params,x)
        loss=F.cross_entropy(logits.transpose(1,2),y,reduction='none')
        acc=(logits.argmax(2)==y).float()
        conf=logits.softmax(2).amax(2)
        l,a,c=[s.mean(1) for s in (loss,acc,conf)]
        r=1/(l+1e-8)
        signals=torch.stack([r/r.max(),a,c],1)
        q=signals@coef
        w=q/q.sum()
    assert torch.isfinite(w).all() and abs(w.sum()-1)<1e-5
    out=[w@p.flatten(1) for p in params]
    if method=='FedHybrid':
        # Eq. 12, lambda=1, epsilon=2. Open interval for inverse Laplace CDF.
        for p in out:
            u=torch.rand(p.shape,generator=noise,dtype=torch.float64).clamp(1e-12,1-1e-12)-.5
            p.add_(-dist.max()/2*u.sign()*torch.log1p(-2*u.abs()))
    return [a.view_as(b) for a,b in zip(out,base)],w,coef

def run(job):
    path,dataset,k,seed=job
    with np.load(path/(dataset+'.npz')) as f:z=dict(f)
    x,y,xt,yt=panel(z,k,seed)
    methods=['FedAvg','AQA','FedHybrid','HybridClean']
    torch.manual_seed(seed)
    net=IDSModel()
    net.network[0]=torch.nn.Linear(x.shape[-1],64)
    start=[p.detach() for p in net.parameters()]
    size=sum(p.numel() for p in start)
    rows=[]
    for rate in [0,60]:
        labels=y.clone()
        rng=np.random.default_rng([seed,431])
        for i in rng.choice(k,round(k/3),replace=False):
            j=rng.choice(y.shape[1],round(rate*y.shape[1]/100),replace=False)
            labels[i,j]=1-labels[i,j]
        for method in methods:
            base=start
            noise=torch.Generator().manual_seed(seed+44000)
            extra=dict(FedAvg=0,HybridClean=0,FedHybrid=0,AQA=12)[method]
            for rnd in range(1,11):
                params=local(base,x,labels,method)
                base,w,coef=aggregate(base,params,x,labels,method,noise)
                logits=forward(base,xt)
                assert torch.isfinite(logits).all()
                codes=(2*yt+logits.argmax(-1)).reshape(-1,yt.shape[-1])
                tn,fp,fn,tp=F.one_hot(codes,4).sum(1).double().T
                f1=100*(tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn))
                rows.append(dict(dataset=dataset,k=k,seed=seed,rate=rate,method=method,rnd=rnd,
                    f1=float(f1.mean()),fp=int(fp.sum()),fn=int(fn.sum()),payload=rnd*k*(8*size+extra),
                    last_weight=float(w[-1]),**(dict(zip('RAC',coef.tolist())) if extra else {})))
    print(dataset,k,seed,flush=True)
    return pd.DataFrame(rows)

if __name__=='__main__':
    path=Path(sys.argv[1])
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        jobs=[(path,'cic',k,s) for k in [15,30,50] for s in SEEDS]
        pd.concat(pool.map(run,jobs)).to_csv(OUT/"extension"/"rounds.csv",index=False)
