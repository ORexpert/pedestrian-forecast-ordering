"""All selection inputs are fixed predictions and associated model scores."""
import torch
def normalize(s,logit):
    return s.softmax(-1) if logit else s/s.sum(-1,keepdim=True)
def scenarios(x,w,kind):
    # [B,20,12,2] -> [B,Z,T,2] proxy trajectories and [B,Z] weights.
    u=torch.arange(1,13,dtype=x.dtype,device=x.device)[None,None,None,:,None]/12
    if kind=='self':return x,w
    mu=(w[:,:,None,None]*x).sum(1,keepdim=True)
    i=x[:,:,None];j=x[:,None,:]
    if kind=='chord':y=.75*i+.25*j
    elif kind=='end':y=i+.25*u.square()*(j[...,11:,:]-i[...,11:,:])
    elif kind=='shift':y=i+.5*u.square()*(j[...,11:,:]-mu[:,None,:,11:,:])
    elif kind=='center':y=mu[:,None]+u.square()*(i[...,11:,:]-mu[:,None,:,11:,:]+.5*(j[...,11:,:]-mu[:,None,:,11:,:]))
    elif kind=='linear':y=mu[:,None]+u*(i[...,11:,:]-mu[:,None,:,11:,:]+.5*(j[...,11:,:]-mu[:,None,:,11:,:]))
    elif kind=='cross':y=j+u.square()*(i[...,11:,:]-j[...,11:,:])
    elif kind=='mix':y=i+u.square()*(.75*j[...,11:,:]+.25*i[...,11:,:]-i[...,11:,:])
    else: raise ValueError(kind)
    return y.flatten(1,2),(w[:,:,None]*w[:,None,:]).flatten(1,2)
def bank(x,w,kind):
    y,q=scenarios(x,w,kind)
    d=torch.linalg.vector_norm(y[:,:,None]-x[:,None],dim=-1)
    return d[...,11].contiguous(),d.mean(-1),q
def penalty(r,kind):
    if kind=='peak':return r
    if kind=='tail':return .1*(r>.1).to(r.dtype)
    if kind=='all':return .1*(r>0).to(r.dtype)
    if kind=='soft':return .1*torch.sigmoid((r-.1)/.025)
    if kind=='none':return r*0
    raise ValueError(kind)
def remove(f,a,q,kind,scale,k0=5):
    n,z,m=f.shape
    rank=f.argsort(dim=-1,stable=True).argsort(-1)
    active=torch.ones((n,m),device=f.device,dtype=torch.bool)
    ar=torch.arange(m,device=f.device)
    def at(x,idx):return x.gather(-1,idx.unsqueeze(-1)).squeeze(-1)
    suffix_max=at(a,rank.argmin(-1))
    peak=torch.zeros_like(suffix_max)
    out=[]
    for k in range(m,k0,-1):
        winners=rank.masked_fill(~active[:,None,:],m+1).topk(2,largest=False,sorted=True).indices
        old=winners[:,:,0];new=winners[:,:,1]
        val=at(a,new)
        next_peak=torch.maximum(peak,suffix_max-val)
        delta=at(f,new)-at(f,old)+scale*(penalty(next_peak,kind)-penalty(peak,kind))
        cost=((old[:,:,None]==ar)*(q*delta)[:,:,None]).sum(1)
        drop=cost.masked_fill(~active,torch.inf).argmin(1)
        out.append(drop)
        active.scatter_(1,drop[:,None],False)
        change=old==drop[:,None]
        peak=torch.where(change,next_peak,peak)
        suffix_max=torch.where(change,torch.maximum(suffix_max,val),suffix_max)
    # The first k0 items are emitted in ID order. All objectives begin at k0.
    first=ar.expand(n,m).masked_fill(~active,m).sort(1).values[:,:k0]
    return torch.cat([first,torch.stack(out[::-1],1)],1)
