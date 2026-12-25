"""Observed kinematics and finite-support suffix protection. All coordinates in metres."""
import torch
import math
def load_scenarios(x,h,style):
    b=len(x)
    def grid(vals):return x.new_tensor(vals)
    time=grid(list(range(1,13)))*.4
    def vel(k):
        u=grid(list(range(k)));u=(u-u.mean())*.4
        return (h[:,-k:]*u[None,:,None]).sum(1)/(u@u)
    v=vel(4)
    if style=='global':v=vel(8)
    if style=='last':v=vel(3)
    speed=v.norm(dim=-1)
    u=torch.arange(24,device=x.device,dtype=x.dtype)*(math.pi/12.)
    dirs=torch.stack((u.cos(),u.sin()),1)
    if style=='native':return x,x.new_full(x.shape[:2],.05)
    if style=='rays':
        z=x[:,:,-1].mean(1);d=(x[:,:,-1]-z[:,None]).norm(dim=2).amax(1)
        end=z[:,None,None]+d[:,None,None,None]*dirs[None,None]*grid([.15,.45,.85,1.25,2,4])[None,:,None,None]
        y=end.flatten(1,2)[:,:,None]*time[None,None,:,None]/4.8
        return y,x.new_full(y.shape[:2],1./y.shape[1])
    if style in ('fan','global','last','broad','near','coast','accelerate'):
        # Constant initial velocity with constant-acceleration ramp to a perturbed velocity
        ramp={'coast':.4,'accelerate':4.8}.get(style,1.2)
        factor=torch.where(time<ramp,time.square()/(2*ramp),time-.5*ramp)
        dv=grid([.1,.24,.45,.75,1.,1.35,1.7,2.1])
        offset=(dv[:,None,None]*dirs[None]).flatten(0,1)
        y=v[:,None,None]*time[None,None,:,None]+offset[None,:,None]*factor[None,None,:,None]
        wg=grid({'near':[4,3,2,1,.5,.5,.5,.5],'broad':[.5,.5,1,1,2,2,2,2]}.get(style,[1]*8))
        q=wg.repeat_interleave(len(dirs)).expand(b,-1)
        return y,q/q.sum(-1,keepdim=True)
    # stop, coast, accelerate, turn left/right. End velocity v' after t_r.
    side=torch.stack((-v[:,1],v[:,0]),1)/speed[:,None].clamp_min(.001)
    direction=torch.stack((side[:,1],-side[:,0]),1)
    direction=torch.where((speed<.08)[:,None],grid([1,0]),direction)
    side=torch.stack((-direction[:,1],direction[:,0]),1)
    scales=grid([0,.25,.5,.75,1,1.25,1.5,1.75,2.])
    angles=grid([-90,-55,-30,-15,0,15,30,55,90])*math.pi/180.
    sp=scales[None,:]*speed.clamp_min(.85)[:,None]
    if style=='physical':sp=scales[None,:].expand(b,-1)
    vec=(direction[:,None,:]*angles.cos()[None,:,None]+side[:,None,:]*angles.sin()[None,:,None])
    delta=(sp[:,:,None,None]*vec[:,None]-v[:,None,None]).flatten(1,2)
    ramp=grid([.6,2.,4.8])[:,None]
    factor=torch.where(time<ramp,time.square()/(2*ramp),time-.5*ramp)
    y=v[:,None,None,None]*time[None,None,None,:,None]+delta[:,None,:,None]*factor[None,:,None,:,None]
    y=y.flatten(1,2)
    return y,x.new_full(y.shape[:2],1/y.shape[1])
def costs(x,y):
    d=(x[:,None]-y[:,:,None]).norm(dim=4)
    return d[...,11].contiguous(),d.mean(-1)
def byrank(f,a):
    ids=f.argsort(dim=2,stable=True);rk=ids.argsort(-1)
    aval=a.gather(2,ids)
    cum=aval.cummax(-1).values
    rises=(cum-aval).cummax(-1).values
    return rk,rises.gather(2,rk),cum.gather(2,rk)
def take(mat,i):return mat.gather(2,i[:,None,None].expand(-1,mat.shape[1],1))
def greedy(f,a,q,coef=0,mode='prefix',tau=.1):
    # For first five, minimize the remaining worst possible loss from any completion.
    rk,env,amax=byrank(f,a)
    b,z,m=f.shape
    used=torch.zeros((b,m),dtype=torch.bool,device=f.device)
    best=f.new_full((b,z,1),torch.inf);rank=rk.new_full((b,z,1),m)
    remain=best;amin=best
    orders=[]
    def weighted(d):
        if mode=='peak':return d
        if mode=='soft':return .1*torch.sigmoid((d-tau)/.025)
        return (d>tau).to(d.dtype)
    for i in range(m):
        better=rk<rank
        tail=torch.where(better,env,remain)
        if i>=5 and mode!='static':
            nxt=torch.where(better,a,cur)
            newup=torch.where(better,amax,up)
            tail=torch.maximum(tail,torch.maximum(newup-amin,real))
        v=torch.minimum(f,best)+coef*weighted(tail)
        score=(v*q[:,:,None]).sum(1).masked_fill(used,torch.inf)
        idx=score.argmin(1)
        used.scatter_(1,idx[:,None],True)
        orders.append(idx)
        flag=take(better,idx)
        rank=torch.minimum(rank,take(rk,idx))
        best=torch.minimum(best,take(f,idx))
        remain=torch.where(flag,take(env,idx),remain)
        cur=torch.where(flag,take(a,idx),cur if i else best)
        up=torch.where(flag,take(amax,idx),up if i else best)
        if i==4:
            amin=cur;real=torch.zeros_like(cur)
        if i>=5:
            real=torch.maximum(real,cur-amin);amin=torch.minimum(amin,cur)
    return torch.stack(orders,1)
