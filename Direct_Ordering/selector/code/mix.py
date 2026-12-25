import torch
from brake import moving,paths
from policy_outer import greedy,costs,load_scenarios
from policy import remove
def scenario(x,h,style):
    br,kind,share=style.split('_')
    y,q=paths(x,h,br)
    q=torch.where(moving(h)[:,None],q,torch.full_like(q,1./q.shape[1]))
    if kind=='only':return y,q
    if kind=='local':z,w=paths(x,h,'recent')
    else:z,w=load_scenarios(x,h,kind)
    w=w.to(x.dtype)
    weight=moving(h).to(x.dtype)[:,None]*float(share)/100
    return torch.cat((y,z),1),torch.cat((q*(1-weight),w*weight),1)
