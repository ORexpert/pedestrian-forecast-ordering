from pathlib import Path
from search import *
import json,numpy as np,time,sys
from banks import inputs,retrieve
D=Path(__file__).resolve().parents[1]
S=D.parent/'Stable_Ordering'
def model(hold,seed):
    assert hold not in json.loads((D/'results'/f'train_{hold}_{seed}.json').read_text())['counts']
    net=Motion().cuda().eval()
    net.load_state_dict(torch.load(D/'weights'/f'{hold}_{seed}.pt',weights_only=True,map_location='cuda'))
    return net
def old(d,f):
    if d in ('Site','Temporal','Forum','October','Winter'):
        x,h,s=inputs(d,f)
        y,g=inputs(d,f,True)
        return x,h,y,retrieve(d,f,'ref'),'ALL'
    with np.load(S/'local'/f'{d}_{f}.npz')as z:
        mask=z['mask'];x,h,y=[z[k][mask]for k in ['x','h','y']]
        refs={k:z[k][mask]for k in ['Score','HYPER_FPS','MTR_NMS','Proposed','Previous','PairRelaxed']}
    return x,h,y,refs,d.split('_')[0] if d in ('VRU','DUT')else 'ETH'
def metrics(x,y,od):
    d=np.linalg.norm(x-y[:,None],axis=-1)
    f=d[:,:,-1];a=d.mean(-1)
    by=f.argsort(axis=1,kind='stable');r=by.argsort(1)
    t=np.arange(len(x))[:,None]
    vals={}
    for k,o in od.items():
        win=by[t,np.minimum.accumulate(r[t,o],1)[:,4:]]
        c=a[t,win];peak=(c-np.minimum.accumulate(c,1)).max(1)
        vals[k]=[100*(peak>.1).mean(),c.mean(),f[t,win].mean(),np.minimum.accumulate(a[t,o],1)[:,4:].mean(),100*(c[:,-1]-c[:,0]>.1).mean()]
    return vals
settings=[('off',0,0,0),('j025',.25,0,0),('j1',1,0,0),('j4',4,0,0),('j16',16,0,0),('term',0,4,0),('peak',0,0,16)]
@torch.inference_mode()
def one(d,f,seed=17,N=256,scale=1.,rounds=6):
    x,h,y,refs,hold=old(d,f)
    net=model(hold,seed)
    output={}
    st=time.time()
    for j in range(0,len(x),480):
        sl=slice(j,j+480)
        X,H=[torch.as_tensor(t[sl],dtype=torch.float32,device='cuda')for t in (x,h)]
        base=torch.stack([torch.as_tensor(refs[k][sl],device='cuda',dtype=torch.int32)for k in ('HYPER_FPS','Score','MTR_NMS')],1)
        F,A=costs(X,sample(net,H,N,scale))
        out=search(F,A,base,settings,rounds,extra=True)
        for k,o in out.items():output.setdefault(k,[]).append(o.cpu().numpy())
    od={k:np.concatenate(o)for k,o in output.items()}
    val=metrics(x,y,{**refs,**od})
    name=f'{d}_{f}_{seed}_{N}_{scale}_{rounds}'
    print(name,len(x),time.time()-st,flush=True)
    for k,v in val.items():print(k,*np.round(v,5))
    (D/'results'/f'pilot_{name}.json').write_text(json.dumps(val,indent=1))
if __name__=='__main__':
    for d in sys.argv[1:]:
        k,f,*args=d.split(':')
        one(k,f,*[t(a)for a,t in zip(args,[int,int,float,int])])
