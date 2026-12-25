"""Common-scenario policy search. No labels. All methods keep the same candidate paths."""
from motion import *
import triton
import triton.language as tl
@triton.jit
def _risk(F,A,O,R, BUD:tl.constexpr, L:tl.constexpr, N:tl.constexpr, OUT:tl.constexpr):
    p=tl.program_id(0)
    b=p//L
    z=tl.arange(0,N)
    offset=b*20*N+z
    bf=tl.full((N,),1.e9,tl.float32)
    wi=tl.full((N,),21,tl.int32)
    ca=tl.full((N,),1.e9,tl.float32)
    ba=tl.full((N,),1.e9,tl.float32)
    low=tl.full((N,),1.e9,tl.float32)
    peak=tl.full((N,),0.,tl.float32)
    err=tl.full((N,),0.,tl.float32)
    first=tl.full((N,),0.,tl.float32)
    for j in tl.static_range(20):
        i=tl.load(O+p*20+j).to(tl.int32)
        f=tl.load(F+offset+i*N)
        a=tl.load(A+offset+i*N)
        use=(f<bf)|((f==bf)&(i<wi))
        bf=tl.minimum(bf,f)
        wi=tl.where(use,i,wi)
        ca=tl.where(use,a,ca)
        ba=tl.minimum(ba,a)
        if j>=4:
            if j==4:
                first=ca
            low=tl.minimum(low,ca)
            peak=tl.maximum(peak,ca-low)
            err+=bf+ca+ba
    tl.store(R+p*OUT,tl.sum(err,0)/(48*N))
    tl.store(R+p*OUT+1,tl.sum((peak>0.1).to(tl.float32),0)/N)
    tl.store(R+p*OUT+2,tl.sum(((ca-first)>0.1).to(tl.float32),0)/N)
    tl.store(R+p*OUT+3,tl.sum(peak,0)/N)

def loss_table(f,a,orders):
    B,L,_=orders.shape
    N=f.size(-1)
    assert f.is_contiguous() and a.is_contiguous() and f.shape==a.shape==(B,20,N) and N in [64,128,256,512,1024,2048]
    out=f.new_empty(B,L,4)
    _risk[(B*L,)](f,a,orders.contiguous(),out,5,L,N,4,num_warps=4 if N>128 else 2)
    return out

@lru_cache(None)
def edit(device,mode):
    seq=[list(range(20))]
    for j in range(5,20):
        for i in range(j):
            if mode=='tail' and i<5:continue
            t=seq[0].copy()
            t[i],t[j]=j,i
            seq.append(t)
    return torch.tensor(seq,device=device)
def costs(x,y):
    d=(x[:,:,None]-y[:,None]).norm(dim=-1)
    return d[:,:,:,-1].contiguous(),d.mean(-1).contiguous()
def search(f,a,base,settings,rounds=6,mode='all',extra=False):
    # settings: tuples (name, jump weight, terminal-only weight, peak weight)
    B=len(f);edits=edit(f.device,mode)
    size=len(edits);L=len(settings)
    mult=f.new_tensor([[1,*s[1:]]for s in settings])
    b=torch.arange(B,device=f.device)
    v=loss_table(f,a,base)
    def cost(v):return (v*mult).sum(-1)
    init=(v[:,:,None]*mult).sum(-1)
    current,index=init.min(1)
    order=base[b[:,None],index]
    out={}
    for it in range(rounds):
        pool=order[:,:,edits].reshape(B,L*size,20)
        table=loss_table(f,a,pool).reshape(B,L,size,4)
        crit=(table*mult[:,None,:]).sum(-1)
        now,idx=crit.min(2)
        order=pool[b[:,None],idx+torch.arange(L,device=f.device)*size]
        if extra and (it+1) in (1,3):
            for j,s in enumerate(settings):out[s[0]+'iter'+str(it+1)]=order[:,j]
        current=now
    out.update({s[0]:order[:,j]for j,s in enumerate(settings)})
    if extra:
        # Same optimization path as error-only. Re-score its final one-exchange neighborhood.
        tbl=table[:,0]
        for j,s in enumerate(settings):
            idx=(tbl*mult[j]).sum(-1).argmin(1)
            out[s[0]+'common']=pool[b,idx]
    return out
