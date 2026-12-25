from pathlib import Path
import numpy as np,sys,time,torch,json
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D/'selector'))
from select_order import select
from selectors_ivc import fps
with np.load(D.parent/'Stable_Ordering/local/PCCSNet_eth.npz')as z:x,h,s=[z[k]for k in ['x','h','s']]
def hyper(x,h,s):
    e=torch.as_tensor(x[:,:,-1],device='cuda')
    return fps((e[:,:,None]-e[:,None]).norm(dim=-1),torch.as_tensor(s,device='cuda')).cpu().numpy()
rows=[]
for n in [1,32,256]:
    for meth in [hyper,select]:
        t=[];torch.cuda.reset_peak_memory_stats()
        for i in range(36):
            idx=17*i
            a=tuple(z[idx:idx+n]for z in (x,h,s))
            torch.cuda.synchronize()
            st=time.perf_counter()
            result=meth(*a)
            torch.cuda.synchronize()
            stop=time.perf_counter()
            if i>=6:t.append((stop-st)*1e3)
        rows.append(dict(name=meth.__name__,n=n,device=torch.cuda.get_device_name(),median_ms=float(np.median(t)),p90=float(np.percentile(t,90)),samples=t))
        print(n,meth.__name__,np.median(t))
(D/'checks/latency.json').write_text(json.dumps(rows,indent=1))
