"""Shared local training, gradient clipping and AQA-FL weighting."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from model import IDSModel
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'
MULT=8.

def clipped(model,x,y):
    # Exact norm for a single example's affine weight and bias gradients.
    # Backpropagate once through the weighted loss, with detached coefficients.
    net=model.network
    a=net[1](net[0](x));b=net[3](net[2](a));z=net[4](b)
    with torch.no_grad():
        r=z.softmax(1)-F.one_hot(y,2)
        v=(r@net[4].weight)*(b>0)
        u=(v@net[2].weight)*(a>0)
        sq=sum((1+inp.square().sum(1))*err.square().sum(1) for inp,err in [(x,u),(a,v),(b,r)])
        scale=sq.clamp_min(1).rsqrt()
    (F.cross_entropy(z,y,reduction='none')*scale).mean().backward()

def fit(base,x,y,method,gen):
    model=copy.deepcopy(base)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    private=method in ['DPAvg','DPAQA']
    for _ in range(5):
        opt.zero_grad()
        if private or method=='ClipAQA':
            clipped(model,x,y)
            if private:
                for p in model.parameters():
                    p.grad.add_(torch.randn(p.shape,generator=gen),alpha=2*MULT/len(y))
        else:
            loss=F.cross_entropy(model(x),y)
            if method=='FedProx':
                loss=loss+.005*sum((p-q.detach()).square().sum() for p,q in zip(model.parameters(),base.parameters()))
            loss.backward()
        opt.step()
    with torch.no_grad():
        if method in ['FedAvg','FedProx','DPAvg']:return model,None
        z=model(x)
        # One bounded joint query, coordinate ranges all in [0,1].
        l=F.cross_entropy(z,y,reduction='none')
        if method in ('DPAQA','ClipAQA'):l=l.clamp_max(5)
        v=torch.stack([l.mean()/5,(z.argmax(1)==y).float().mean(),z.softmax(1).amax(1).mean()])
        if method=='DPAQA':
            v=(v+torch.randn(3,generator=gen)*np.sqrt(3)*MULT/len(y)).clamp(0,1)
        return model,(float(v[0])*5,float(v[1]),float(v[2]))

def weights(q,m):
    if q[0] is None:return np.full(len(q),1/len(q))
    l,a,c=np.asarray(q).T
    r=1/(l+1e-8);r/=r.max()
    score=.4*r*(m!='NoR')+.4*a*(m!='NoA')+.2*c*(m!='NoC')
    return score/score.sum()
