from motion import *
from pathlib import Path
import json,numpy as np,sys,time,hashlib
D=Path(__file__).resolve().parents[1]
S=D.parent/'Stable_Ordering'
def data(hold):
    hg={}
    for path in sorted((S/'results').glob('bank_*.json')):
        m=json.loads(path.read_text());key=m['dataset'].split('_')[0]
        if key==hold:continue
        with np.load(S/'local'/f"{m['run']}_{m['fold']}.npz")as z:
            v=np.concatenate([z['h'],z['y']],1)[z['mask']]
            for k in ['h','y']:assert hashlib.sha256(z[k].tobytes()).hexdigest()==m[k],k
        hg.setdefault(key,[]).append(v)
    vals=[];counts={};w=[]
    for k,p in hg.items():
        v=np.concatenate(p)
        # deduplicate repeats of the same motion across forecast fits
        _,ii=np.unique(np.round(v,5).reshape(len(v),-1),axis=0,return_index=True)
        vals.append(v[ii]);counts[k]=len(ii)
        w.extend([len(ii)**(-.65)]*len(ii))
    v=torch.as_tensor(np.concatenate(vals),dtype=torch.float32,device='cuda')
    g=v@axis(v[:,:8])
    dist=torch.tensor(w,dtype=torch.float64,device='cuda').cumsum(0)
    return g,dist/dist[-1],counts
def fit(hold,seed,pool,steps=3600,B=1024):
    g,dist,counts=pool
    torch.manual_seed(seed)
    net=Motion().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00045,total_steps=steps,pct_start=.1)
    trace=[];st=time.time()
    for i in range(steps):
        idx=torch.searchsorted(dist,torch.rand(B,dtype=torch.float64,device='cuda')).clamp_max_(len(g)-1)
        flip=torch.stack([torch.ones(B,device='cuda'),2*torch.randint(2,(B,),device='cuda')-1],1)
        aug=g[idx]*flip[:,None]*(.85+.30*torch.rand(B,1,1,device='cuda'))
        h,y=aug[:,:8],aug[:,8:]
        h=h+torch.randn_like(h)*.008
        h=h-h[:,-1:]
        z=encode(h,y)+torch.randn(B,6,device='cuda')*.025
        loss=-logp(net(h),z).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
        if i==0 or (i+1)%300==0:
            val=loss.item()
            assert np.isfinite(val)
            trace.append([i+1,val]);print(hold,seed,trace[-1],round(time.time()-st,1),flush=True)
    tag=f'{hold}_{seed}'
    torch.save(net.state_dict(),D/'weights'/f'{tag}.pt')
    (D/'results'/f'train_{tag}.json').write_text(json.dumps(dict(seed=seed,hold=hold,counts=counts,steps=steps,batch=B,seconds=time.time()-st,trace=trace,params=sum(p.numel() for p in net.parameters())),indent=1))
if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    for job in sys.argv[1:]:
        h,*seeds=job.split(':')
        pool=data(h)
        for s in seeds:fit(h,int(s),pool)
