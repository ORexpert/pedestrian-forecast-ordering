from panels_direct import *
from decision import infer,seeds
from assess_new import stats,csvout
from trust import standard
from net import Geo,order
import torch,time
from functools import lru_cache
@lru_cache(None)
def grads(seed,mode):
    net=Geo().cuda().eval()
    net.load_state_dict(torch.load(D/'weights'/f'grad_{seed}_{mode}.pt',weights_only=True,map_location='cuda'))
    return net
@torch.inference_mode()
def adapt(x,h,s):
    out={}
    for seed in seeds:
        for mode in ['off','direct','low','margin']:
            net=grads(seed,mode)
            piece=[]
            for i in range(0,len(x),1536):
                X,H,S0=[torch.as_tensor(v[i:i+1536],device='cuda',dtype=torch.float32)for v in (x,h,s)]
                flip=X.new_tensor([1.,-1.])
                mask=torch.zeros_like(S0,dtype=torch.bool)
                z=standard(net(X,H,S0,mask))+standard(net(X*flip,H*flip,S0,mask))
                piece.append(order(z))
            out[f'grad{mode}.free.{seed}']=torch.cat(piece).cpu().numpy()
    return out
def check(file):
    for line in (D/'plans'/file).read_text().splitlines():
        sig,k=line.split(maxsplit=1)
        assert sha(D/k)==sig,k
def make(d,f):
    x,h,s=read_new(d,f)
    ref=load_od(d,f,'ref')
    od={}
    t=time.time()
    for seed in seeds:
        od.update(infer(x,h,ref,'ALL',seed,detail=True))
        print(d,f,seed,len(od),round(time.time()-t,2))
    save_od(d,f,'main',od)
def seal(d,f):
    x,h,s=read_new(d,f)
    od=load_od(d,f,'main')
    od.update(adapt(x,h,s/s.sum(1,keepdims=True)))
    save_od(d,f,'orders',od)
    print('sealed',d,f,len(od))
def assess(d,f):
    x,h,s=read_new(d,f)
    y,g=read_new(d,f,True)
    od={**load_od(d,f,'ref'),**load_od(d,f,'orders')}
    p=D/d/'private'
    if d=='Fresh':extra={k:(np.load(p/(k+'.npy')),g)for k in ['unique_history','without_jul30']}
    elif d=='Newsite':
        sc=np.load(p/'scenario.npy');extra={'corridor':(sc==0,g),'crossing':(sc==1,g)}
    else:raise KeyError(d)
    assert all(mask.dtype==bool for mask,_ in extra.values())
    rows=stats(dict(dataset=d,predictor='PCCSNet',run=d,fold=f),x,y,g,od,extra)
    csvout(D/'results'/f'test_{d}_{f}.csv',rows)
    print('evaluated',d,f,len(x),len(od))
if __name__=='__main__':
    stage=sys.argv[1];j=int(sys.argv[2])
    check('decision.sha256');check('evaluation.sha256')
    if stage in ['seal','assess']:check('networks.sha256')
    if stage=='assess':
        check('orders.sha256')
        assert len((D/'plans/orders.sha256').read_text().splitlines())==10
    q=[[],[],[],[]];cnt=np.zeros(4)
    for d,f in sorted(pairs, key=lambda t:t[0],reverse=True):
        i=int(cnt.argmin());q[i].append((d,f));cnt[i]+=13437 if d=='Newsite' else 4518
    for d,f in q[j]:dict(make=make,seal=seal,assess=assess)[stage](d,f)
