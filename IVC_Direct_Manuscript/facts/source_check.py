"""Read-only audit of existing input banks and released summaries."""
from pathlib import Path
import hashlib,json,numpy as np,collections,itertools
P=Path(__file__).resolve().parent
D=P.parents[1]/'Direct_Ordering'
S=D.parent/'Stable_Ordering'
ag=collections.defaultdict(list)
summary=collections.defaultdict(lambda:collections.Counter())
for p in sorted((S/'results').glob('bank_*.json')):
    info=json.loads(p.read_text())
    path=S/'local'/f"{info['run']}_{info['fold']}.npz"
    with np.load(path)as z:
        h,y,m=z['h'],z['y'],z['mask']
    for k,t in [('h',h),('y',y)]:
        assert hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()==info[k]
    assert info['eligible']==m.sum() and info['n']==len(m)
    ag[info['dataset'].split('_')[0]].append(np.concatenate((h,y),1)[m])
    summary[info['dataset']+':'+info['model']].update(n=len(m),selected=int(m.sum()),banks=1)
counts={}
for key,v in ag.items():
    x=np.concatenate(v)
    ii=np.unique(np.round(x,5).reshape(len(x),-1),axis=0,return_index=True)[1]
    counts[key]=len(ii)
    ag[key]=x[ii]
for name in ['ALL']+list(counts):
    for seed in [17,31,43]:
        q=json.loads((D/'results'/f'train_{name}_{seed}.json').read_text())
        assert q['counts']=={k:c for k,c in counts.items()if k!=name}
for name in ['Fresh','Newsite']:
    histories=[]
    for fold in ['eth','hotel','univ','zara1','zara2']:
        with np.load(D/name/'banks'/f'{fold}.npz')as z:histories.append(np.concatenate([z['history'],z['target']],1))
    assert all(np.array_equal(h,histories[0])for h in histories[1:])
    ag[name]=histories[0]
def pairwise(x):
    i,j=np.triu_indices(8,1)
    x=np.linalg.norm(x[:,i]-x[:,j],axis=-1)
    return set(q.tobytes()for q in np.rint(x*1000).astype('<i4'))
sig={k:pairwise(v) for k,v in ag.items()}
overlap={k+':'+l:len(sig[k]&sig[l])for k,l in itertools.combinations(sig,2)}
data=dict(source_banks=summary,counts=counts,unique_sum=sum(counts.values()),same_pairwise_history_to_mm=overlap)
(P/'source_check.json').write_text(json.dumps(data,indent=2))
print(data)
def canonical(x,l):
    x=x[:,:l]
    y=np.rint(x*1e5).astype('<i4')
    return {r.tobytes() for r in y}
def exact(x,l):
    y=x[:,:l].copy().astype(float)
    y[y==0]=0.
    return {r.tobytes() for r in y}
f=ag['Fresh']
mm={k:v for k,v in sig.items() if k in counts}
cross=set.union(*mm.values())&sig['Fresh']
fids=np.array([next(iter(pairwise(h[None])))in cross for h in f])
total={'rounded_mm_matching_rows':int(fids.sum()),'median_max_pairwise_m':np.asarray([np.linalg.norm(h[:,None]-h[None],axis=-1).max()for h in f[fids]]).tolist(),'matches':{}}
for l in [8,20]:
    for k,fn in [('exact',exact),('rounded_10um',canonical)]:
        keys=set.union(*[fn(ag[t],l)for t in counts])
        total['matches'][k+'_'+str(l)]=dict(distinct=len(fn(f,l)&keys),rows=sum(int(bool(fn(h[None],l)&keys))for h in f))
print(total)
data['cross_Fresh']=total
(P/'source_check.json').write_text(json.dumps(data,indent=2))
for length in [8,20]:
    sq=set.union(*[exact(ag[t],length)for t in counts])&exact(f,length)
    for v in sq: print(length,np.frombuffer(v,dtype=float).reshape(length,2))
import sys
sys.path.insert(0,str(D/'validation'))
from cpu import evaluate
filt={}
for fold in ['eth','hotel','univ','zara1','zara2']:
    with np.load(D/'Fresh'/'banks'/f'{fold}.npz')as z:distance=np.linalg.norm(z['paths'].astype(float)-z['target'].astype(float)[:,None],axis=-1);groups=z['group']
    with np.load(D/'local'/f'Fresh_{fold}_ref.npz')as z:filt.setdefault('HYPER_FPS',[]).append(evaluate(z['HYPER_FPS'].astype(int),distance[:,:,-1],distance.mean(-1)))
    with np.load(D/'local'/f'Fresh_{fold}_orders.npz')as z:
        for k in ['guard','sharedOff']:
            for seed in [17,31,43]:filt.setdefault(k,[]).append(evaluate(z[f'{k}.free.{seed}'].astype(int),distance[:,:,-1],distance.mean(-1)))
pat={k:np.mean(v,axis=0) for k,v in filt.items()}
tests={}
for name,mask in [('all',np.ones(len(groups),dtype=bool)),('nonzero_history',~np.all(f[:,:8]==0,axis=(1,2))),('no_cross_mm',~fids)]:
    results={'n':int(mask.sum()),'groups':len(np.unique(groups[mask]))}
    for k in ['HYPER_FPS','sharedOff']:
        x=pat[k]-pat['guard'];v=np.mean(x[mask],axis=0)
        results[k]=dict(zip(['gain','C','F','A'],v.tolist()))
    tests[name]=results
data['cross_Fresh']['posthoc_sensitivity']=tests
print(tests)
(P/'source_check.json').write_text(json.dumps(data,indent=2))
