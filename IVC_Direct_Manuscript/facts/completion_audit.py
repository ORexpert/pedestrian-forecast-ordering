"""Independent first-winner recursion and all-prefix tests for post-hoc validation."""
from pathlib import Path
import sys,itertools,numpy as np,pandas as pd,json
P=Path(__file__).resolve().parent
D=P.parents[1]/'Direct_Ordering'
sys.path.insert(0,str(P.parent/'tools'))
from completions import prob
def forward(c,tau):
    # survival[r,q] given winner r and min value c_q observed so far
    # First among ranks 0..r-1 is uniform. Larger ranks can never win.
    m,n=c.shape
    prefix=np.zeros_like(c,dtype=float)
    out=np.empty_like(prefix)
    for r in range(n):
        if r==0:cur=np.ones_like(prefix)
        else:cur=prefix/r
        out[:,r]=1.-cur[:,r]
        change=c[:,r,None]-c
        prefix+=np.where(change>tau,0.,np.where(change<0.,cur[:,r,None],cur))
    return out
def exhaustive():
    rng=np.random.default_rng(4031)
    tested=0;maxerr=0;cases=0
    for n in range(2,9):
        order=np.array(list(itertools.permutations(range(n))))
        # costs with both exact ties and equality to threshold
        for sample in range(4):
            f=rng.integers(0,n,size=n)
            a=rng.integers(0,7,size=n).astype(float)
            by=np.lexsort((np.arange(n),f))
            c=a[by]
            rank=by.argsort()
            q=forward(c[None],2.)[0]
            w=prob(c[None],2.)[0]
            maxerr=max(maxerr,np.abs(q-w).max())
            for start in range(1,n):
                # Each mask groups exactly the permutations of a fixed first set and suffix.
                rankseq=np.minimum.accumulate(rank[order],1)[:,start-1:]
                p=rankseq[:,0]
                curve=c[rankseq]
                peak=np.zeros(len(curve))
                for x,y in itertools.combinations(range(curve.shape[1]),2):
                    peak=np.maximum(peak,curve[:,y]-curve[:,x])
                key=(1<<order[:,:start]).sum(1)
                u,ii,ix=np.unique(key,return_index=True,return_inverse=True)
                mx=np.zeros(len(u));mn=np.full(len(u),np.inf)
                np.maximum.at(mx,ix,peak)
                np.minimum.at(mn,ix,peak)
                prefixwinner=p[ii]
                assert np.all(prefixwinner[ix]==p)
                best=np.maximum(0,c[0]-c[prefixwinner])
                worst=np.array([max([0.]+[c[i]-c[j]for i,j in itertools.combinations(range(x+1),2)])for x in prefixwinner])
                assert np.array_equal(best,mn) and np.array_equal(worst,mx)
                y=np.bincount(ix,weights=(peak>2.))/np.bincount(ix)
                maxerr=max(maxerr,np.max(np.abs(q[prefixwinner]-y)))
                tested+=len(order);cases+=len(u)
    assert maxerr<1e-12
    return dict(all_orders_with_repeated_prefix_sizes=tested,sets=cases,max_abs_err=maxerr)
def audit():
    exact=exhaustive()
    rows=pd.read_csv(P/'prefix_rates_by_unit.csv')
    records=[];errmax=0;errrates=0;total=0
    for d in ['Fresh','Newsite']:
        for f in ['eth','hotel','univ','zara1','zara2']:
            archive=D.parent/'candidate_metrics'/f'{d}_{f}.npz'
            with np.load(archive,allow_pickle=False) as z:
                a,fde,g=z['ade'],z['fde'],z['unit'].astype(int)
            u=np.arange(len(g))
            ind=np.lexsort((np.broadcast_to(np.arange(20),fde.shape),fde),axis=1)
            rank=ind.argsort(1)
            c=a[u[:,None],ind]
            q=forward(c,.1)
            s=prob(c,.1)
            errmax=max(errmax,np.max(np.abs(q-s)));total+=q.size
            ref=rows.query('panel==@d and fold==@f')
            with np.load(archive,allow_pickle=False) as z1:
                z2=z1
                for key,b in ref.groupby('method'):
                    ids=[z1[key]]if key in z1 else [z2[f'{key}.free.{seed}']for seed in (17,31,43)]
                    vals=np.mean([q[u,rank[u[:,None],idset[:,:5]].min(1)] for idset in ids],axis=0)
                    t=np.array([100*vals[g==item].mean()for item in b.unit])
                    errrates=max(errrates,np.max(np.abs(t-b.uniform.to_numpy())))
    assert max(errmax,errrates)<1e-10
    return dict(exhaustive=exact,max_abs_err_real=errmax,values=total,group_rates_checked=len(rows),max_abs_err_pp_grouped=errrates)
if __name__=='__main__':
    results=audit()
    print(results)
    (P/'completion_audit.json').write_text(json.dumps(results,indent=2))
