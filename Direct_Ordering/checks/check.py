"""Independent CPU oracle for the Direct_Ordering GPU loss_table and search.
Run from Direct_Ordering using CUDA_VISIBLE_DEVICES=3 bash run.sh checks/check.py.
Synthetic inputs only. The oracle never imports any forecasting model or data.
"""
from pathlib import Path
import itertools as it
import json, hashlib, math, os
import numpy as np
import torch, triton
import search as impl

HERE=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
seed=981241
rng=np.random.default_rng(seed)
f32=np.float32
tau=f32(.10)
device='cuda'
stats=dict(seed=seed,search_sha256=sha(impl.__file__),checker_sha256=sha(__file__),
          hardware=torch.cuda.get_device_name(0),torch=str(torch.__version__),
          triton=triton.__version__,numpy=np.__version__,loss_table_rows=0,
          order_scenario_evaluations=0,search_output_rows=0,
          event_mismatches=0,terminal_mismatches=0,search_permutation_mismatches=0,
          max_abs_error=[0.]*4,common_inequalities_checked=0,
          common_strict_improvements=0)
def cuda(x):
    return torch.as_tensor(x,device=device)
def orders(b,l):
    return rng.random((b,l,20)).argsort(2).astype('int32')
def valid(o):
    assert o.shape[-1]==20 and (np.sort(o,axis=-1)==np.arange(20)).all()

def ref(f,a,o):
    # Independently evaluate the winner at EACH prefix by comparing lexicographic
    # ranks (endpoint error, original id). All 120 pairs are then considered.
    n=f.shape[-1]
    label=np.argsort(f,axis=0,kind='stable').astype(np.int32)
    rk=np.argsort(label,axis=0).astype(np.int16)
    byid=rk[o]  # order, position, scenario
    ade=a[o]
    ar=np.arange(n)
    cs=[];sums=np.zeros((len(o),n),np.float64)
    for k in range(5,21):
        r=np.min(byid[:,:k],axis=1)
        wi=label[r,ar]
        c=a[wi,ar]
        cs.append(c)
        sums+=f[wi,ar].astype(np.float64)+c+np.min(ade[:,:k],axis=1)
    peaks=np.zeros_like(cs[0])
    for prev,nxt in it.combinations(cs,2):
        np.maximum(peaks,nxt-prev,out=peaks)
    return np.stack((sums.mean(1)/48,(peaks>tau).mean(1),
                     (cs[-1]-cs[0]>tau).mean(1),peaks.mean(1,dtype=np.float64)),1)
def checked(f,a,o):
    valid(o)
    b,l,_=o.shape
    n=f.shape[-1]
    assert f.dtype==a.dtype==np.float32 and f.shape==a.shape==(b,20,n)
    cpu=np.stack([np.concatenate([ref(ff,aa,oo[j:j+256]) for j in range(0,l,256)])
                  for ff,aa,oo in zip(f,a,o)])
    gpu=impl.loss_table(cuda(f),cuda(a),cuda(o)).cpu().numpy()
    err=np.abs(gpu-cpu)
    stats['loss_table_rows']+=b*l
    stats['order_scenario_evaluations']+=b*l*n
    stats['max_abs_error']=np.maximum(stats['max_abs_error'],err.max((0,1))).tolist()
    stats['event_mismatches']+=int(np.count_nonzero(err[:,:,1]))
    stats['terminal_mismatches']+=int(np.count_nonzero(err[:,:,2]))
    assert not err[:,:,1:3].any(), (gpu,cpu)
    np.testing.assert_allclose(gpu,cpu,rtol=8e-7,atol=5e-7)
    assert np.all(cpu[:,:,2]<=cpu[:,:,1])
    return cpu

def test_table():
    stats['scenario_counts']=[64,128,256,512,1024,2048]
    for n in stats['scenario_counts']:
        f=rng.uniform(0,7,(2,20,n)).astype('float32')
        a=rng.uniform(0,4,(2,20,n)).astype('float32')
        # Mixture of generic costs and endpoint ties.
        f[1]=np.round(f[1]);a[1]=np.round(a[1]*10)/10
        checked(f,a,orders(2,11))
    # Distances from synthetic 12-step paths, not just unrestricted synthetic costs.
    x=rng.normal(size=(2,20,12,2)).astype('float32')
    y=rng.normal(size=(2,128,12,2)).astype('float32')
    x[:,2,-1]=x[:,17,-1];x[:,11]=x[:,0]
    d=np.linalg.norm(x[:,:,None]-y[:,None],axis=-1)
    tg=impl.costs(cuda(x),cuda(y))
    f,a=[v.cpu().numpy()for v in tg]
    stats['cost_max_abs_error']=[]
    for z,u in [(f,d[:,:,:,-1]),(a,d.mean(-1))]:
        stats['cost_max_abs_error'].append(float(abs(z-u).max()))
        np.testing.assert_allclose(z,u,rtol=1e-6,atol=1e-6)
    checked(f,a,orders(2,23))
    # Below, exactly at, and above one float32 0.10. The fourth example
    # recovers before K=20. The fifth rises by <.10 twice and >.10 in total.
    # All FDEs equal, so encountering the lower ID changes the winner.
    f=np.zeros((7,20,64),np.float32);a=f.copy()
    o=np.broadcast_to(np.arange(19,-1,-1,dtype='int32'),(7,1,20)).copy()
    for row,val in enumerate([np.nextafter(tau,f32(0)),tau,np.nextafter(tau,f32(1))]):
        a[row,0]=val
    a[3,8]=f32(.25)
    a[4,:8]=f32(.12);a[4,8:15]=f32(.06)
    a[5,18]=f32(.6) # transient entirely before K=5, must be ignored
    a[6,4:15]=f32(.75);a[6,1:3]=f32(.25) # repeated violations still count once
    boundary=checked(f,a,o)[:,0,1:3]
    expected=[[0,0],[0,0],[1,1],[1,0],[1,1],[0,0],[1,0]]
    np.testing.assert_array_equal(boundary,expected)
    stats['threshold_cases_event_terminal']=boundary.astype(int).tolist()
    # Exhaust all orders on seven free positions straddling K=5, other IDs fixed.
    ix=np.array([0,4,5,8,12,16,19]);size=math.factorial(len(ix))
    o=np.tile(np.arange(20,dtype='int32'),(2,size,1))
    o[:,:,ix]=np.array(list(it.permutations(ix)))
    assert len(np.unique(o[0],axis=0))==size
    f=rng.random((2,20,64),dtype=np.float32)
    a=rng.random((2,20,64),dtype=np.float32)
    f[1]=np.round(f[1]*4)
    checked(f,a,o)
    stats['exhaustive_positions_zero_based']=ix.tolist()
    stats['exhaustive_orders_per_case']=size
    stats['exhaustive_cases']=len(f)

def neighbors(mode):
    # Independent generation via unordered pairs; preserve first-minimum tie order.
    pairs=[(j,i) for i,j in it.combinations(range(20),2)
           if j>=5 and (mode=='all' or i>=5)]
    out=np.tile(np.arange(20),(len(pairs)+1,1))
    for k,(j,i) in enumerate(sorted(pairs),1):
        out[k,[i,j]]=[j,i]
    assert len(np.unique(out,axis=0))==len(out)==(181 if mode=='all' else 106)
    return out

config=[('off',0,0,0),('low',.25,0,0),('mid',1,0,0),('high',4,0,0),
        ('higher',16,0,0),('terminal',0,4,0),('peak',0,0,16)]
weights=np.array([[1,*s[1:]] for s in config])
def check_search(mode,n,rounds=6,constant=False):
    # Dyadic costs and weights ensure exact agreement including equal optima:
    # a multiple of 3/16 divided by 48*N has a power-of-two denominator.
    b=1 if constant else 3
    f=rng.integers(0,25,(b,20,n)).astype('float32')*f32(3/16)
    a=rng.integers(0,15,(b,20,n)).astype('float32')*f32(3/16)
    if constant:f[:]=1.5;a[:]=.75
    base=orders(b,3);options=neighbors(mode)
    got=impl.search(cuda(f),cuda(a),cuda(base),config,rounds=rounds,mode=mode,extra=True)
    expected={}
    vals=checked(f,a,base)
    common=[]
    for name,j,t,p in config:
        w=np.array([1,j,t,p],np.float64)
        row=np.arange(b)
        best=base[row,np.argmin(vals@w,axis=1)]
        for turn in range(1,rounds+1):
            pool=best[:,options]
            table=checked(f,a,pool)
            if name=='off' and turn==rounds:
                for conf,weight in zip(config,weights):
                    choice=np.argmin(table@weight,axis=1)
                    expected[conf[0]+'common']=pool[row,choice]
                    if conf[2:]==(0,0):
                        common.append(table[row,choice])
            best=pool[row,np.argmin(table@w,axis=1)]
            if turn in (1,3):expected[name+'iter'+str(turn)]=best
        expected[name]=best
    assert set(expected)==set(got)
    for key,v in expected.items():
        o=got[key].cpu().numpy();valid(o)
        bad=int(np.count_nonzero((o!=v).any(1)))
        stats['search_permutation_mismatches']+=bad
        stats['search_output_rows']+=b
        np.testing.assert_array_equal(o,v,err_msg=f'{mode} N={n} {key}')
        if constant:np.testing.assert_array_equal(o,base[:,0])
    # For the same final off neighborhood, as lambda increases, the selected
    # event rate cannot rise and selected average error cannot fall.
    dif=np.diff(np.stack(common),axis=0)
    assert (dif[:,:,0]>=0).all() and (dif[:,:,1]<=0).all()
    stats['common_inequalities_checked']+=int(dif[:,:,0].size*2)
    stats['common_strict_improvements']+=int((dif[:,:,1]<0).sum())
    stats.setdefault('search_cases',[]).append(dict(mode=mode,rounds=rounds,
           batch=b,scenarios=n,all_tied=constant,neighborhood_size=len(options)))

if __name__=='__main__':
    with torch.inference_mode():
        test_table()
        print('Tables OK',stats['max_abs_error'],flush=True)
        for mode in ('all','tail'):
            check_search(mode,64,6)
            check_search(mode,128,3)
            check_search(mode,64,1,constant=True)
            print(mode,'OK',flush=True)
    assert stats['common_strict_improvements']>0
    stats['search_settings']=config
    stats['passed']=True
    assert sha(impl.__file__)==stats['search_sha256']
    (HERE/'results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))
