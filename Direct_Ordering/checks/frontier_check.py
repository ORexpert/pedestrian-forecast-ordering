"""Independent CPU check of the shared menu and constraints, synthetic cases only.
Run from Direct_Ordering with CUDA_VISIBLE_DEVICES=3 bash run.sh checks/frontier_check.py.
"""
from pathlib import Path
import json
import numpy as np
import torch
import frontier
from check import cuda, ref, neighbors, valid, sha

here=Path(__file__).resolve().parent
seed=54214
rng=np.random.default_rng(seed)
stats=dict(seed=seed,hardware=torch.cuda.get_device_name(0),
           hashes={Path(p).name:sha(p) for p in [__file__,here/'check.py',
                   frontier.__file__,Path(frontier.__file__).with_name('search.py')]},
           cases=[],oracle_rows=0,outputs_compared=0,discrepancies=0,guard_violations=0,
           common_tradeoff_violations=0,strict_event_drops_off_to_jump=0,
           strict_event_drops_off_to_guard=0)

def compare_row(f,a,initial,steps,tail):
    # Scalar per-start CPU oracle. Track all tested orders along both trajectories,
    # not just the best candidates. Recompute each budget and test all 120 pairs.
    moves=neighbors('tail' if tail else 'all')
    def evaluate(o):
        stats['oracle_rows']+=len(o)
        return np.concatenate([ref(f,a,o[k:k+64]) for k in range(0,len(o),64)])
    s=evaluate(initial)
    routes=[('off',0,1),('jump',2,1),('terminal',2,2),('peak',10,3)]
    menu=[(initial,s)]
    answer={}
    for key,lam,column in routes:
        def choose(vals):return int(np.argmin(vals[:,0]+lam*vals[:,column]))
        order=initial[choose(s)]
        for i in range(steps):
            cand=order[moves]
            v=evaluate(cand)
            if key in ('jump','off'):menu.append((cand,v))
            order=cand[choose(v)]
        answer[key]=order
    # Break ties in phase, objective, then neighbor order.
    menu=[menu[0]]+[menu[r+1+k*steps]for r in range(steps)for k in range(2)]
    pool,data=[np.concatenate(x) for x in zip(*menu)]
    avg,evt,term,rise=data.T
    cap=avg[0]
    eligible=avg<=cap
    chosen={}
    def save(key,cost,ok=None):
        indices=np.arange(len(pool)) if ok is None else np.flatnonzero(ok)
        winner=indices[np.argmin(cost[indices])]
        chosen[key]=data[winner]
        answer[key]=pool[winner]
    save('sharedOff',avg)
    save('sharedJump',avg+2*evt)
    save('guard',avg+2*evt,eligible)
    save('sharedTerminal',avg+2*term)
    save('sharedPeak',avg+10*rise)
    save('light',avg+.5*evt)
    save('heavy',avg+6*evt)
    save('strict',avg+6*evt,eligible)
    save('delta',avg+2*evt,avg<=avg.min()+.01)
    save('zero',evt,eligible)
    for key in ['guard','strict','zero']:
        stats['guard_violations']+=int(chosen[key][0]>cap)
    for seq in [('sharedOff','light','sharedJump','heavy'),
                ('sharedOff','guard','strict','zero')]:
        en=np.stack([chosen[k]for k in seq])
        change=en[1:]-en[:-1]
        # 'zero' minimizes event only, without an error tie break. Its error
        # must still be >= that of a finite-weight optimum (same feasible set).
        stats['common_tradeoff_violations']+=int(np.sum((change[:,0]<0)|(change[:,1]>0)))
    stats['strict_event_drops_off_to_jump']+=int(chosen['sharedOff'][1]>chosen['sharedJump'][1])
    stats['strict_event_drops_off_to_guard']+=int(chosen['sharedOff'][1]>chosen['guard'][1])
    assert len(pool)==len(initial)+2*len(moves)*steps
    return answer,len(pool)

@torch.inference_mode()
def run(kind,n,steps,b,tail):
    base=np.argsort(rng.random((b,3,20)),axis=2).astype(np.int32)
    if tail:
        # Keep the head constant across starts, a prerequisite to fix the
        # first five IDs throughout tail-only search and selection.
        for k in range(b):
            for i in [1,2]:
                base[k,i,:5]=base[k,0,:5]
                base[k,i,5:]=rng.permutation(base[k,0,5:])
    if kind=='continuous':
        f=rng.uniform(.02,4,(b,20,n)).astype(np.float32)
        a=rng.uniform(.05,2,(b,20,n)).astype(np.float32)
    else:
        f=rng.integers(0,25,(b,20,n)).astype(np.float32)*np.float32(3/16)
        a=rng.integers(0,15,(b,20,n)).astype(np.float32)*np.float32(3/16)
        if kind=='identical':
            f[:]=1.5;a[:]=.75
    gpu={}
    for detail in [True,False]:
        out=frontier.frontier(cuda(f),cuda(a),cuda(base),rounds=steps,detail=detail,fix=tail)
        gpu[detail]={k:x.cpu().numpy() for k,x in out.items()}
    assert set(gpu[False])=={'off','jump','sharedOff','sharedJump','guard'}
    for kk in gpu[False]:
        np.testing.assert_array_equal(gpu[True][kk],gpu[False][kk])
    for j in range(b):
        refdict,msize=compare_row(f[j],a[j],base[j],steps,tail)
        assert set(refdict)==set(gpu[True])
        for detail,ds in gpu.items():
            for key,array in ds.items():
                valid(array)
                if tail:np.testing.assert_array_equal(array[j,:5],base[j,0,:5])
                if kind=='identical':np.testing.assert_array_equal(array[j],base[j,0])
                stats['outputs_compared']+=1
                if not np.array_equal(array[j],refdict[key]):
                    stats['discrepancies']+=1
                    row=ref(f[j],a[j],np.stack([array[j],refdict[key]]))
                    raise AssertionError((key,kind,j,array[j],refdict[key],row))
    stats['cases'].append(dict(kind=kind,scenarios=n,steps=steps,batch=b,tail=tail,shared_menu_size=msize))
    print(stats['cases'][-1],flush=True)

if __name__=='__main__':
    for tail in [False,True]:
        run('dyadic',64,8,4,tail)
        run('identical',64,3,1,tail)
        run('continuous',512,2,1,tail)
    assert not (stats['discrepancies'] or stats['guard_violations'] or stats['common_tradeoff_violations'])
    assert stats['hashes']['frontier.py']==sha(frontier.__file__)
    stats['passed']=True
    (here/'frontier_results.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))
