"""Binary architecture adaptations for the Table VI offline comparison."""
import sys, copy
from pathlib import Path
import matched as m
import torch, pandas as pd, numpy as np
from torch import nn
torch.set_num_threads(1)
import os
OUT=Path(os.getenv('AQA_COMPARISON_DIR', 'results/comparison'))
class Conv(nn.Conv1d):
 def forward(self,x):
    out=nn.functional.linear(nn.functional.pad(x,(1,1)).unfold(2,3,1).transpose(1,2).flatten(2),self.weight.flatten(1),self.bias)
    return out.transpose(1,2)
def model(key,d):
    L=nn.Linear
    if key=='R16':return nn.Sequential(L(d,5),nn.ReLU(),L(5,2),nn.ReLU(),L(2,2))
    def conv(a,b):return Conv(a,b,3,padding=1)
    layers=[nn.Unflatten(1,(1,d)),conv(1,32),nn.ReLU()]
    assert key=='R15'
    if key=='R15': layers.extend([nn.BatchNorm1d(32),nn.Dropout(.2)])
    layers.extend([conv(32,16),nn.ReLU(),nn.BatchNorm1d(16),nn.Dropout(.2),nn.Flatten()])
    if key=='R15':
        return nn.Sequential(*layers,L(16*d,32),nn.ReLU(),nn.Dropout(.2),L(32,16),nn.ReLU(),nn.Dropout(.2),L(16,4),nn.ReLU(),L(4,1))
def fit(key,x,y):
    net=model(key,x.size(-1))
    for rnd in range(10):
        states=[]
        for a,b in zip(x,y):
            client=copy.deepcopy(net)
            optimizer=torch.optim.Adam(client.parameters(),lr=.001)
            for _ in range(5):
                optimizer.zero_grad()
                pred=client(a)
                loss=nn.functional.binary_cross_entropy_with_logits(pred[:,0],b.float()) if key=='R15' else nn.functional.cross_entropy(pred,b)
                loss.backward()
                optimizer.step()
            states.append(client.state_dict())
        state=net.state_dict()
        for name,w in state.items():
            if not w.is_floating_point():w.copy_(states[0][name]);continue
            mean=torch.stack([s[name] for s in states]).mean(0)
            w.copy_(mean)
    return net.eval()
def metrics(score,y):
    from sklearn.metrics import average_precision_score
    assert torch.isfinite(score).all()
    tn,fp,fn,tp=np.bincount((2*y+(score>.5)).numpy(),minlength=4)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,macro=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),fpr=fp/(fp+tn),ap=average_precision_score(y,score))

def run(job):
    key,d,seed=job
    src=sources[d]
    rows=[]
    for part in ['iid','skew']:
        (x,y,xt,yt,*_),digest=m.allocate(src,seed,6,part=='skew')
        torch.manual_seed(seed)
        net=fit(key,x,y)
        with torch.no_grad():
            logits=net(xt)
            score=logits[:,0].sigmoid() if key=='R15' else logits.softmax(1)[:,1]
        rows.append(dict(dataset=d,seed=seed,partition=part,train_hash=digest,method=key,**metrics(score,yt)))
    return rows

def init(path):
    global sources
    sources={d:m.pools(path,d) for d in m.DATA}

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor,as_completed
    keys=sys.argv[3:] or ['R15','R16']
    groups={k:[] for k in keys}
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=init,initargs=(Path(sys.argv[1]),)) as pool:
        jobs=[pool.submit(run,(k,d,seed)) for d in m.DATA for seed in m.SEEDS for k in keys]
        for f in as_completed(jobs):
            rows=f.result()
            k=rows[0]['method']
            groups[k].extend(rows)
            pd.DataFrame(groups[k]).sort_values(['dataset','seed','partition']).to_csv(OUT/(k+'.csv'),index=False)
            print(k,rows[0]['dataset'],rows[0]['seed'],flush=True)
