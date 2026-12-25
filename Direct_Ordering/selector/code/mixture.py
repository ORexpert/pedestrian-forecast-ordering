from motion import *
from frozen import scenario,STYLE
def subsample(Y,p,n):
    idx=torch.searchsorted(p.cumsum(1),((torch.arange(n,device=p.device)+.5)/n).expand(len(Y),-1).contiguous()).clamp_max_(p.shape[1]-1)
    return Y.gather(1,idx[:,:,None,None].expand(-1,-1,12,2))
def scenarios(net,x,h,N,kind):
    y=sample(net,h,N)
    if kind=='learn':return y
    z,p=scenario(x,h,STYLE)
    kin=subsample(z,p,N)
    if kind=='motion':return kin
    if kind in ('quarter','half','wide'):
        k={'quarter':N//4,'half':N//2,'wide':3*N//4}[kind]
        return torch.cat([sample(net,h,N-k),subsample(z,p,k)],1)
    if kind=='native':
        # physical paths and model proposals equally likely within the auxiliary mass
        return torch.cat([sample(net,h,N//2),subsample(z,p,N//4),subsample(x,x.new_full(x.shape[:2],.05),N//4)],1)
    raise KeyError(kind)
