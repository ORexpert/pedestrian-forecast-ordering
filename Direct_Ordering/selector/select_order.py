"""Stand-alone numerical interface with existing scores, past positions and forecasts only."""
from pathlib import Path
import torch,numpy as np,sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from decision import infer
@torch.inference_mode()
def anchors(x,s):
    end=torch.as_tensor(x[:,:,-1],device='cuda',dtype=torch.float64)
    q=torch.as_tensor(s,device='cuda',dtype=torch.float64)
    ids=torch.arange(len(q),device=q.device)
    d=(end[:,:,None]-end[:,None]).norm(dim=-1)
    native=q.argsort(dim=1,descending=True,stable=True)
    hyper=[]; dist=torch.full_like(q,torch.inf)
    left=torch.ones_like(q,dtype=torch.bool)
    for k in range(20):
        new=(q if k==0 else dist.masked_fill(~left,-1)).argmax(1)
        hyper.append(new)
        left[ids,new]=False
        dist=torch.minimum(dist,d[ids,new])
    # Equivalent suppression schedule, for nonnegative probabilities only.
    # MTR's score sort determines the fallback order, including tie behavior.
    ranked=q.argsort(dim=1,descending=True)
    allowed=q>0
    left=torch.ones_like(q,dtype=torch.bool)
    out=[]
    for k in range(20):
        candidates=torch.where(allowed.any(1,keepdim=True),allowed,left)
        first=candidates.gather(1,ranked).to(torch.int32).argmax(1)
        new=ranked[ids,first]
        out.append(new)
        allowed&=d[ids,new]>=2.5
        left[ids,new]=False
    return {'Score':native.cpu().numpy(),'HYPER_FPS':torch.stack(hyper,1).cpu().numpy(),'MTR_NMS':torch.stack(out,1).cpu().numpy()}
def select(x,h,s,seed=17):
    if not(len(h)>0 and x.shape==(len(h),20,12,2)and s.shape==(len(h),20)and h.shape==(len(h),8,2)):
        raise ValueError('Expected forecasts [B,20,12,2], history [B,8,2], probabilities [B,20]')
    if not np.allclose(h[:,-1],0,atol=1e-6) or min(s.min(),s.sum(1).min())<0 or (s.sum(1)<=0).any() or not all(np.isfinite(a).all()for a in (x,h,s)):
        raise ValueError('Finite metric paths centred at the last observation and nonnegative score mass required')
    if seed not in (17,31,43):raise ValueError('Unexpected seed')
    return infer(x,h,anchors(x,s),'ALL',seed)[f'guard.free.{seed}']
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('source');arg.add_argument('out');arg.add_argument('--seed',type=int,default=17)
    a=arg.parse_args()
    with np.load(a.source)as z:
        od=select(z['paths'],z['history'],z['scores'],a.seed)
    np.save(a.out,od,allow_pickle=False)
