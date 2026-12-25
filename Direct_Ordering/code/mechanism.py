"""Post-hoc controls. Match the E ceiling in every scoring arm. Compare changed cases on new independent Sobol points."""
from panels_direct import *
from decision import trained,seeds
from frontier import *
from mixture import scenarios,scenario,STYLE
from assess_new import stats,csvout
from motion import axis,decode
def replay(f,a,base):
    b=torch.arange(len(f),device=f.device)
    step=edit(f.device,'all')
    W=f.new_tensor([[1,0,0,0],[1,2,0,0]])
    order=base
    costs=[loss_table(f,a,base)]
    od=[order]
    centers=order[b[:,None],(costs[0][:,:,None]*W).sum(-1).argmin(1)]
    for i in range(8):
        pool=centers[:,:,step].flatten(1,2)
        t=loss_table(f,a,pool)
        ix=(t.unflatten(1,(2,len(step)))*W[:,None]).sum(-1).argmin(2)
        centers=pool[b[:,None],ix+torch.arange(2,device=f.device)*len(step)]
        od.append(pool);costs.append(t)
    tab=torch.cat(costs,1);pool=torch.cat(od,1)
    e,j,u,p=tab.unbind(-1)
    ids={key:t.masked_fill(e>e[:,:1],torch.inf).argmin(1)for key,t in dict(guard=e+2*j,sharedOff=e,capTerminal=e+2*u,capPeak=e+10*p).items()}
    ids['HYPER_FPS']=torch.zeros_like(ids['guard'])
    return {k:pool[b,t]for k,t in ids.items()},torch.stack([tab[b,t]for t in ids.values()],1)
def held(net,x,h):
    # Independent scramble and half-step shift of the kinematic quantiles. Same fitted model.
    flip=h.new_tensor([1.,-1.]);a=axis(h);g=h@a
    both=torch.cat([g,g*flip],0)
    p,m,s=net(both)
    u=torch.quasirandom.SobolEngine(7,scramble=True,seed=8731).draw(768).to(h.device)
    z=torch.erfinv(2*u[:,1:].clamp(1.e-6,1-1.e-6)-1)*math.sqrt(2)
    ix=torch.searchsorted(p.exp().cumsum(1),u[:,0].expand(len(p),-1).contiguous()).clamp_max_(m.size(1)-1)
    ix=ix[:,:,None].expand(-1,-1,6)
    k=m.gather(1,ix)+s.gather(1,ix)*z
    left,right=decode(both,k).chunk(2)
    y=torch.cat([left,right*flip],1)@a.transpose(1,2)[:,None]
    K,w=scenario(x,h,STYLE)
    ii=torch.searchsorted(w.cumsum(1),((torch.arange(512,device=x.device)+.25)/512).expand(len(x),-1).contiguous()).clamp_max_(K.shape[1]-1)
    return torch.cat([y,K.gather(1,ii[:,:,None,None].expand(-1,-1,12,2))],1)
@torch.inference_mode()
def run(d,f):
    x,h,s=read_new(d,f)
    expected=load_od(d,f,'orders')
    ref=load_od(d,f,'ref')
    dec={};rows=[]
    for seed in seeds:
        net=trained('ALL',seed)
        accum=[];out={};re=[]
        for i in range(0,len(x),384):
            sl=slice(i,i+384)
            X,H=[torch.as_tensor(v[sl],device='cuda',dtype=torch.float32)for v in [x,h]]
            base=torch.stack([torch.as_tensor(ref[k][sl],device='cuda',dtype=torch.int32)for k in ['HYPER_FPS','Score','MTR_NMS']],1)
            f0,a0=costs(X,scenarios(net,X,H,1024,'quarter'))
            od,t=replay(f0,a0,base)
            accum.append(t); rr=loss_table(*costs(X,held(net,X,H)),torch.stack(list(od.values()),1))
            re.append(rr)
            for k,o in od.items():out.setdefault(k,[]).append(o)
        for key,q in out.items():
            v=torch.cat(q).cpu().numpy()
            if key=='HYPER_FPS':assert np.array_equal(v,ref[key]);continue
            label=f'{key}.free.{seed}'
            if key in ('guard','sharedOff'):assert np.array_equal(v,expected[label])
            dec[label]=v
        for group,matrix in [('search',accum),('new_draw',re)]:
            z=torch.cat(matrix).cpu().numpy().astype(float)
            a,b,t,p,r=z.transpose(1,0,2)
            assert np.isfinite(z).all()
            if group=='search':
                assert (a[:,0]<=r[:,0]).all() and (a[:,1]<=b[:,1]+1e-6).all()
                assert (a[:,0]-b[:,0]-2*(b[:,1]-a[:,1])<=1e-6).all()
            for label,v in [('sharedOff',b),('HYPER_FPS',r),('capPeak',p),('capTerminal',t)]:
                rows.append(dict(dataset=d,fold=f,seed=seed,group=group,ref=label,n=len(z),
                    gain=100*(v[:,1]-a[:,1]).mean(),E_mm=1000*(v[:,0]-a[:,0]).mean(),worse_E=int((a[:,0]>v[:,0]+1e-6).sum()),
                    win=int((v[:,1]>a[:,1]).sum()),lose=int((v[:,1]<a[:,1]).sum())))
    csvout(D/'results'/f'draw_{d}_{f}.csv',rows)
    y,g=read_new(d,f,True)
    csvout(D/'results'/f'mechanism_{d}_{f}.csv',stats(dict(dataset=d,predictor='PCCSNet',run=d,fold=f),x,y,g,dict(Score=ref['Score'],HYPER_FPS=ref['HYPER_FPS'],**dec)))
    print(d,f,'OK',len(x),flush=True)
if __name__=='__main__':
    jobs=[[],[],[],[]];n=np.zeros(4)
    for d,f in sorted(pairs,key=lambda z:z[0],reverse=True):
        i=int(n.argmin());jobs[i].append((d,f));n[i]+=13437 if d=='Newsite' else 4518
    for d,f in jobs[int(sys.argv[1])]:run(d,f)
