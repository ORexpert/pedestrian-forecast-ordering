import torch,math
from policy_outer import costs,greedy,load_scenarios
from policy import remove
def moving(h):return h[:,0].norm(dim=-1)>=.5
def paths(x,h,style):
    # speed window, relative braking horizon or distance, lateral fan width
    t=x.new_tensor(range(1,13))*.4
    def vel(k):
        u=x.new_tensor(range(k));u=(u-u.mean())*.4
        return (h[:,-k:]*u[None,:,None]).sum(1)/(u@u)
    par=dict(base=(6,.55,1.),direct=(8,.55,1.),recent=(4,.55,1.),narrow=(6,.25,1.),
        wide=(6,1.,1.),early=(6,.55,.6),late=(6,.55,1.6),soft=(4,.35,1.),
        long=(8,1.,1.),uncertain=(8,.25,1.),twist=(8,.55,1.),curved=(6,.55,1.))
    k,wid,horizon=par[style]
    v=vel(k);speed=v.norm(dim=-1).clamp_min(.15)
    dr=v/speed[:,None];perp=torch.stack((-dr[:,1],dr[:,0]),1)
    a=x.new_tensor([.5,1,1.5,2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.5,8.,12.])*horizon
    tl=t[None,:]
    if style=='early':a=a+1
    brake=torch.where(tl<a[:,None],tl-.5*tl**2/a[:,None],.5*a[:,None])
    coast=x.new_tensor([.72,.8,.86,.9,.95,1.,1.05,1.1,1.14,1.2,1.28])[:,None]*tl
    fwd=torch.cat((brake,coast),0)
    if style=='twist':
        init=.6
        r=(tl-init).clamp_min(0)
        fwd[:len(a)]=tl-torch.where(r<a[:,None],.5*r*r/a[:,None],r-.5*a[:,None])
    hzn=x.new_tensor([-2,-1.5,-1,-.6,-.3,0,.3,.6,1,1.5,2])*wid
    side=(fwd/fwd[:,-1:])**(2 if style=='curved' else 1)
    y=v[:,None,None,None]*fwd[None,:,None,:,None]+perp[:,None,None,None]*side[None,:,None,:,None]*hzn[None,None,:,None,None]
    y=y.flatten(1,2)
    weights=torch.ones(y.shape[:2],device=x.device,dtype=x.dtype)
    if style=='soft':weights=weights*torch.exp(-hzn.square()/.4).repeat(len(fwd))[None]
    if style=='uncertain':weights[:,:len(a)*len(hzn)]*=2
    # Slow mover. Hold or accelerate at 1m/s^2 to walking speed then coast, in any direction.
    angles=torch.arange(y.shape[1],device=x.device,dtype=x.dtype)*2.399963229728653
    dirs=torch.stack((angles.cos(),angles.sin()),1)
    length=(torch.arange(y.shape[1],device=x.device,dtype=x.dtype)%25)*.32
    length[length<1.1]=0
    stationary=dirs[:,None,:]*(length[:,None]*torch.where(t<1.,t*t/2,t-.5)[None]/4.3)[:,:,None]
    mask=moving(h)
    return torch.where(mask[:,None,None,None],y,stationary[None]),weights/weights.sum(1,keepdim=True)
