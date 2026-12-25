from panels_direct import *
from decision import infer,seeds
from assess_new import stats,csvout
from banks import inputs,retrieve
import time
def schedule(j):
    bins=[[] for _ in range(4)]
    cnt=np.zeros(4)
    infos=[read(p)for p in (S/'results').glob('bank_*.json')]
    for m in sorted(infos,key=lambda v:(-v['eligible'],v['run'],v['fold'])):
        i=int(cnt.argmin());bins[i].append(m);cnt[i]+=m['eligible']
    assert len(infos)==52
    return bins[j]
def process(m,stage):
    d,f=m['run'],m['fold']
    hold=m['dataset'].split('_')[0] if stage=='dev' else 'ALL'
    if stage=='dev':
        with np.load(S/'local'/f'{d}_{f}.npz')as z:
            mask=z['mask'];x,h,y,g=[z[k][mask]for k in ('x','h','y','g')]
            refs={k:z[k][mask]for k in names}
            assert all(hashlib.sha256(np.ascontiguousarray(z[k],dtype='<i8').tobytes()).hexdigest()==m['orders'][k] for k in names)
    else:
        x,h,_=inputs(d,f)
        y,g=inputs(d,f,True)
        refs=retrieve(d,f,'ref')
    meta=dict(dataset=m['dataset'],predictor=m['model'],run=d,fold=f)
    od=dict(refs)
    start=time.time()
    for seed in seeds:
        assert hold not in read(D/'results'/f'train_{hold}_{seed}.json')['counts']
        od.update(infer(x,h,refs,hold,seed))
    rows=stats(meta,x,y,g,od)
    csvout(D/'results'/f'{stage}_{d}_{f}.csv',rows)
    write(D/'results'/f'hash_{d}_{f}.json',{k:hashlib.sha256(o.astype('uint8').tobytes()).hexdigest()for k,o in od.items()})
    print(stage,d,f,len(x),time.time()-start,flush=True)
if __name__=='__main__':
    j=int(sys.argv[1])
    for d,f in [(d,f)for d in ['Temporal','Site']for f in folds][j::4]:
        process(dict(run=d,dataset=d,fold=f,model='PCCSNet'),'previous')
    for m in schedule(j):process(m,'dev')
