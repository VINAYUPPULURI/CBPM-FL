"""Table VI benchmark. Paper-specific adaptations are documented in results/comparison."""
from compare_arch import *
from extension import forward,local,aggregate

def lsh(b,p,rnd,state):
    # R13 author core with layerwise Gaussian sign projections and equal simulated latencies.
    import hashlib
    delta=[v-u for v,u in zip(p,b)]
    if not state:
        gen=torch.Generator().manual_seed(42)
        state.extend([[torch.randn(5,v.size(0),generator=gen) for v in b],[v[-1] for v in delta]])
    dist=sum(((a@v.reshape(6,v.size(1),-1)>0)!=(a@u.reshape(u.size(0),-1)>0)).flatten(1).sum(1) for a,v,u in zip(state[0],delta,state[1])).numpy()
    ranks=lambda v:(6-np.argsort(np.argsort(v)))/5
    scores=(ranks(np.ones(6))+ranks(dist))/2
    point=int(hashlib.sha256(f'{rnd}_42'.encode()).hexdigest(),16)%100000000/1e8
    start=np.searchsorted(np.cumsum(scores/scores.sum()),point,side='right')
    state[1]=[v[(start+np.arange(3))%6].mean(0) for v in delta]
    return [u+v for u,v in zip(b,state[1])]
def train(key,init,x,y):
    b=init
    state=[]
    for r in range(10):
        p=local(b,x,y,key)
        if key in ('AQA','FedAvg','FedProx'):
            b=aggregate(b,p,x,y,key,None)[0]
        elif key=='R13':
            b=lsh(b,p,r,state)
        else:
            raise ValueError(key)
    return b

if __name__=='__main__':
    rows=[]
    for d in m.DATA:
        src=m.pools(Path(sys.argv[1]),d)
        for seed in m.SEEDS:
            torch.manual_seed(seed)
            net=m.IDSModel()
            net.network[0]=nn.Linear(src[0].shape[1],64)
            init=[v.detach() for v in net.parameters()]
            for part in ['iid','skew']:
                (x,y,xt,yt,*_),digest=m.allocate(src,seed,6,part=='skew')
                for key in sys.argv[2:]:
                    b=train(key,init,x,y)
                    rows.append(dict(dataset=d,seed=seed,partition=part,train_hash=digest,method=key,**metrics(forward(b,xt).softmax(1)[:,1],yt)))
            pd.DataFrame(rows).to_csv(OUT/('rules_'+sys.argv[2]+'.csv'),index=False)
            print(d,seed,flush=True)
