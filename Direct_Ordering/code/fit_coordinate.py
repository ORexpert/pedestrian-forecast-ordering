from coordinate import gradient
from net import Geo,gaps
from train import data
from panels_direct import D,write
import torch,time,sys
def train(pool,seed,mode,steps=3600,B=768):
    torch.manual_seed(seed)
    X,cdf,counts=pool
    net=Geo().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0005,total_steps=steps,pct_start=.12)
    trace=[];start=time.time();tag=f'grad_{seed}_{mode}'
    for i in range(steps):
        idx=torch.searchsorted(cdf,torch.rand(B,device='cuda',dtype=torch.float64)).clamp_max_(len(X[0])-1)
        x,h,s,f,a=[v[idx]for v in X[:5]]
        flip=torch.stack([torch.ones(B,device='cuda'),torch.randint(2,(B,),device='cuda')*2-1],1)
        noise=torch.randn_like(s)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=net(x*flip[:,None,None],h*flip[:,None],s,torch.zeros_like(s,dtype=torch.bool))
        sigma=1.-.72*i/(steps-1)
        lam={'off':0.,'direct':2.,'low':.5,'margin':0.}[mode]
        grad,e,j=gradient(v,f,a,sigma,noise,lam)
        loss=(v*grad).sum(1).mean()
        if mode=='margin':
            by=f.argsort(dim=1,stable=True)
            loss=loss+2*torch.sigmoid(gaps(v.gather(1,by),a.gather(1,by))/.32).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        if i==0 or (i+1)%300==0:
            assert torch.isfinite(loss)
            trace.append([i+1,e.item(),j.item()])
            print(tag,trace[-1],time.time()-start,flush=True)
    torch.save(net.state_dict(),D/'weights'/f'{tag}.pt')
    write(D/'results'/f'train_{tag}.json',dict(mode=mode,hold='ALL',counts=counts,seed=seed,steps=steps,batch=B,trace=trace,seconds=time.time()-start,params=sum(p.numel()for p in net.parameters())))
if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    pool=data('ALL')
    for seed in [17,31,43]:train(pool,seed,['off','direct','low','margin'][int(sys.argv[1])])
