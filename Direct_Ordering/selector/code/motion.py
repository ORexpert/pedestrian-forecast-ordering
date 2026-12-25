"""Motion-only conditional path sampler. Coordinates in m. Last observation = 0."""
import torch,math
from torch import nn
from functools import lru_cache

def axis(h):
    v=-h[:,0]+.5*(h[:,6]-h[:,1])
    r=v.norm(dim=-1,keepdim=True)
    u=torch.where(r>.02,v/r.clamp_min(.02),h.new_tensor([1.,0.]))
    return torch.stack([u,torch.stack([-u[:,1],u[:,0]],1)],2)
def velocity(h):
    return (-h[:,0]/7*.4+(h[:,4:]*h.new_tensor([-.3,-.1,.1,.3])[None,:,None]).sum(1)*.6)
def encode(h,y):
    # triangular change of variables. Exact endpoint and two bridge knots.
    u,v,w=y[:,3],y[:,7],y[:,11]
    return torch.cat([(w-velocity(h)*12)*.6,(u-w/3)*2.,(v-.5*(u+w))*3.],-1)
def decode(h,z):
    w=z[:,:,:2]/.6+velocity(h)[:,None]*12
    u=z[:,:,2:4]*.5+w/3
    v=z[:,:,4:6]/3+.5*(u+w)
    knots=torch.stack([w*0,u,v,w],2)
    t=torch.arange(1,5,device=z.device,dtype=z.dtype)*.25
    return (knots[:,:,:-1,None,:]+knots.diff(dim=2)[:,:,:,None,:]*t[:,None]).flatten(2,3)
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
    def forward(self,x):return x+.35*self.f(x)
class Motion(nn.Module):
    def __init__(self,d=256,m=16):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(44,d),*[Residual(d)for _ in range(4)],nn.LayerNorm(d),nn.Linear(d,m*13))
    def forward(self,h):
        v=h.diff(dim=1)
        features=torch.cat([h.flatten(1),5*v.flatten(1),5*(v-v.mean(1,keepdim=True)).flatten(1)],1)
        r=self.net(features.clamp(-8,8)).float().reshape(len(h),-1,13)
        return r[:,:,0].log_softmax(1),5*torch.tanh(r[:,:,1:7]/5),.024+nn.functional.softplus(r[:,:,7:]-1.)
def logp(dist,t):
    p,mu,sc=dist
    return torch.logsumexp(p-((.5*((t[:,None]-mu)/sc).square()+sc.log()).sum(2)),1)-3*math.log(2*math.pi)
@lru_cache(maxsize=6)
def grid(device,n):
    u=torch.quasirandom.SobolEngine(7,scramble=True,seed=181).draw(n).to(device)
    return u[:,0].contiguous(),torch.erfinv(2*u[:,1:].clamp(1.e-6,1-1.e-6)-1)*math.sqrt(2)
def sample(model,h,n,scale=1.):
    a=axis(h)
    g=h@a
    flip=h.new_tensor([1.,-1.])
    both=torch.cat([g,g*flip],0)
    p,m,s=model(both)
    u,z=grid(h.device,n//2)
    ix=torch.searchsorted(p.exp().cumsum(1),u.expand(len(p),-1).contiguous()).clamp_max_(m.size(1)-1)
    ix=ix[:,:,None].expand(-1,-1,6)
    k=m.gather(1,ix)+scale*s.gather(1,ix)*z
    left,right=decode(both,k).chunk(2)
    return torch.cat([left,right*flip],1)@a.transpose(1,2)[:,None]
