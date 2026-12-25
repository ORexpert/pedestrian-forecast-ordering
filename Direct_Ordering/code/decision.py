"""Fixed selection interface. No labels or source IDs enter the rule."""
from motion import Motion
from frontier import frontier,costs,torch
from mixture import scenarios
from pathlib import Path
import numpy as np
from functools import lru_cache
D=Path(__file__).resolve().parents[1]
seeds=[17,31,43]
@lru_cache(None)
def trained(hold,seed):
    net=Motion().cuda().eval()
    net.load_state_dict(torch.load(D/'weights'/f'{hold}_{seed}.pt',weights_only=True,map_location='cuda'))
    return net
@torch.inference_mode()
def infer(x,h,ref,hold,seed,detail=False,bs=384):
    net=trained(hold,seed)
    out={}
    for i in range(0,len(x),bs):
        sl=slice(i,i+bs)
        X,H=[torch.as_tensor(v[sl],dtype=torch.float32,device='cuda')for v in [x,h]]
        base=torch.stack([torch.as_tensor(ref[k][sl],dtype=torch.int32,device='cuda') for k in ['HYPER_FPS','Score','MTR_NMS']],1)
        y=scenarios(net,X,H,1024,'quarter')
        f,a=costs(X,y)
        res=frontier(f,a,base,rounds=8,detail=detail)
        if detail:
            # The first five IDs here must be unchanged from HYPER.
            locked=frontier(f,a,base[:,:1],rounds=8,fix=True)
            res.update({'fixed'+k:o for k,o in locked.items()if k in ('off','guard','sharedOff','sharedJump')})
            for kind in ['learn','motion']:
                fm,am=costs(X,scenarios(net,X,H,1024,kind))
                alt=frontier(fm,am,base,rounds=8)
                res.update({kind+k:o for k,o in alt.items()if k in ('guard','sharedOff','sharedJump')})
        for key,v in res.items():out.setdefault(key,[]).append(v)
    od={k+'.free.'+str(seed):torch.cat(v).cpu().numpy()for k,v in out.items()}
    for k,o in od.items():
        assert (np.sort(o,1)==np.arange(20)).all()
        if k.startswith('fixed'):assert np.array_equal(o[:,:5],ref['HYPER_FPS'][:,:5])
    return od
