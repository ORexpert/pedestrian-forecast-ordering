"""Conditional gradient of the expected trajectory ordering objective under Gaussian score noise."""
import torch,math
from functools import lru_cache
@lru_cache(None)
def move_all(n,device):
    moves=[]
    for i in range(n):
        pos=[]
        for t in range(n):
            a=list(range(n));a.insert(t,a.pop(i));pos.append(a)
        moves.append(pos)
    return torch.tensor(moves,device=device),torch.tensor([[k for k in range(n) if k!=i]for i in range(n)],device=device)
@torch.no_grad()
def gradient(v,f,a,sigma,noise,lam):
    n=v.size(1)
    z=v+noise*sigma
    u,idx=z.sort(dim=1,descending=True,stable=True)
    moves,other=move_all(n,v.device)
    # In the common noisy order move each item to every insertion slot.
    by=f.argsort(dim=1,stable=True)
    r=by.argsort(dim=1).gather(1,idx)
    w=r[:,moves]
    pick=w.cummin(-1).values[:,:,:,4:]
    row=torch.arange(len(v),device=v.device)[:,None,None,None]
    a1=a.gather(1,by);f1=f.gather(1,by)
    C=a1[row,pick]
    F=f1[row,pick]
    A=a1[row,w].cummin(-1).values[:,:,:,4:]
    e=(C+F+A).mean(-1)/3.
    j=(C-C.cummin(-1).values).amax(-1)>.1
    val=e+lam*j
    # Moving up over the t-th largest *other* score changes loss from L[t+1] to L[t].
    dev=(u[:,other]-v.gather(1,idx)[:,:,None])/sigma
    den=torch.exp(-.5*dev.square())/(math.sqrt(2*math.pi)*sigma)
    grad=(-val.diff(dim=2)*den).sum(-1)
    return grad.scatter(1,idx,grad),e.diagonal(dim1=1,dim2=2).mean(),j.diagonal(dim1=1,dim2=2).float().mean()
