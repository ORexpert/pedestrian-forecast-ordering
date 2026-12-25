"""Run from Direct_Ordering via bash run.sh ../IVC_Direct_Manuscript/tools/illustrate.py"""
from pathlib import Path
import torch,numpy as np
from frontier import edit,costs,loss_table
from decision import trained
from mixture import scenarios
from panels_direct import read_new,load_od
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'rendering'
out.mkdir(exist_ok=True)
@torch.inference_mode()
def plot_data():
    x,h,s=read_new('Fresh','eth')
    y,g=read_new('Fresh','eth',True)
    refs=load_od('Fresh','eth','ref')
    mine=load_od('Fresh','eth','orders')
    base0=refs['HYPER_FPS']
    order=mine['guard.free.17']
    d=np.linalg.norm(x-y[:,None],axis=3)
    a=d.mean(2);f=d[:,:,-1]
    idx=f.argsort(1,kind='stable')
    r=idx.argsort(1)
    row=np.arange(len(x))[:,None]
    def view(od):
        win=idx[row,np.minimum.accumulate(r[row,od],1)[:,4:]]
        v=a[row,win]
        return win,v,(v-np.minimum.accumulate(v,1)).max(1)
    u,cu,pu=view(base0)
    w,cw,pw=view(order)
    # Illustration criteria include a transient rise in FPS and a non-increasing alternative.
    valid=np.where((pu>.15)&(pw<.0001)&(cu[:,-1]<cu[:,0])&(cw[:,0]<=cu[:,0])&(np.linalg.norm(h[:,0],axis=1)>2)&(cu.max(1)<1.6))[0]
    print('illustrations',len(valid),valid[:25]);assert len(valid)
    for i in sorted(set(valid//384)):
        sl=slice(i*384,(i+1)*384)
        X,H=[torch.as_tensor(q[sl],device='cuda',dtype=torch.float32)for q in (x,h)]
        base=torch.stack([torch.as_tensor(refs[k][sl],device='cuda',dtype=torch.int32)for k in ['HYPER_FPS','Score','MTR_NMS']],1)
        net=trained('ALL',17)
        sim=scenarios(net,X,H,1024,'quarter')
        fx,ax=costs(X,sim)
        b=torch.arange(len(X),device='cuda')
        step=edit(fx.device,'all');W=fx.new_tensor([[1,0,0,0],[1,2,0,0]])
        v=[loss_table(fx,ax,base)];opts=[base]
        c=base[b[:,None],(v[0][:,:,None]*W).sum(-1).argmin(1)]
        for j in range(8):
            pool=c[:,:,step].flatten(1,2);t=loss_table(fx,ax,pool)
            ii=(t.unflatten(1,(2,len(step)))*W[:,None]).sum(-1).argmin(2)
            c=pool[b[:,None],ii+torch.arange(2,device='cuda')*len(step)]
            v.append(t);opts.append(pool)
        v=torch.cat(v,1);opts=torch.cat(opts,1)
        E,J=v[:,:,0],v[:,:,1]
        sel=(E+2*J).masked_fill(E>E[:,:1],torch.inf).argmin(1)
        assert np.array_equal(opts[b,sel].cpu().numpy(),order[sl])
        for t in valid[valid//384==i]:
            j=t%384
            target=v[j].cpu().numpy()
            q=[0,E[j].argmin().item(),sel[j].item()]
            print(t,np.round(cu[t],2),np.round(cw[t],2),target[q,:2].round(3).tolist(),flush=True)
            np.savez(out/f'case{t}.npz',h=h[t],x=x[t],y=y[t],c1=cu[t],c2=cw[t],u=u[t],w=w[t],sim=sim[j].cpu().numpy(),q=q,v=target[:,:2],order=order[t],ref=base0[t],a=a[t],f=f[t])
plot_data()
