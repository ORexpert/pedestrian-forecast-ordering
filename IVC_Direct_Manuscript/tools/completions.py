"""Post-hoc analytical reference for the realized prefixes. No changes to policies."""
from pathlib import Path
import numpy as np,itertools,hashlib, json,csv
D=Path(__file__).resolve().parents[2]/'Direct_Ordering'
OUT=Path(__file__).resolve().parents[1]/'facts'
def prob(c,tau=.1):
    # Columns are the fixed initial winner's endpoint rank, best = 0.
    # P(state) tracks the index holding max ADE on a reverse scan, joint with survival.
    m,n=c.shape
    mass=np.zeros((m,n));mass[:,0]=1.
    ans=np.zeros_like(mass)
    for i in range(1,n):
        delta=c[:,:i]-c[:,i:i+1]
        live=delta<=tau
        ans[:,i]=1.-(mass[:,:i]*live).sum(1)
        inc=1./(i+1)
        mass[:,i]=(mass[:,:i]*(delta<0)).sum(1)*inc
        mass[:,:i]*=1.-inc*((~live)|(delta<0))
    return ans.clip(0,1)
def brute():
    rng=np.random.default_rng(195)
    num=0;seen=0;err=0.
    # Every order of the relevant residual set is equally likely.
    for n in range(2,9):
        c=rng.integers(0,12,(48,n)).astype(float)
        p=prob(c,2.)
        for k in range(1,n):
            idx=np.array(list(itertools.permutations(range(k))))
            visits=np.minimum.accumulate(np.column_stack([np.full(len(idx),k),idx]),axis=1)
            curve=c[:,visits]
            jump=(curve-np.minimum.accumulate(curve,2)).max(2)>2.
            np.testing.assert_array_equal(jump.all(1), (c[:,0]-c[:,k])>2.)
            np.testing.assert_array_equal(jump.any(1), (np.maximum.accumulate(c[:,:k+1],1)-c[:,:k+1]).max(1)>2.)
            err=max(err,float(np.abs(jump.mean(1)-p[:,k]).max()))
            seen+=jump.size;num+=len(c)
    assert err<1e-12
    return dict(cases=num,orders=seen,maxerror=err)
def calc(panel,fold):
    archive=D.parent/'candidate_metrics'/f'{panel}_{fold}.npz'
    with np.load(archive,allow_pickle=False) as z:
        a, fde, groups = z['ade'], z['fde'], z['unit'].astype(int)
    idx=fde.argsort(axis=1,kind='stable');r=idx.argsort(1)
    b=np.arange(len(a))
    c=a[b[:,None],idx]
    table=prob(c);maxrise=np.maximum.accumulate(np.maximum.accumulate(c,1)-c,1)
    assert np.isfinite(table).all()
    gates=[]
    with np.load(archive,allow_pickle=False) as od:
        rr=od
        for name in ['HYPER_FPS','guard','fixedguard','sharedOff','Score','MTR_NMS']:
            val=[]
            for seed in ([0]if name in rr else [17,31,43]):
                order=rr[name]if name in rr else od[f'{name}.free.{seed}']
                win=np.minimum.accumulate(r[b[:,None],order],1)[:,4:]
                path=c[b[:,None],win]
                jump=((path-np.minimum.accumulate(path,1)).max(1)>.1)
                p=win[:,0]
                force=c[:,0]-c[b,p]>.1
                may=maxrise[b,p]>.1
                uni=table[b,p]
                assert (force<=jump).all()and(jump<=may).all()and(uni+1e-12>=force).all()and(uni<=may+1e-12).all()
                val.append(np.column_stack([jump,force,may,uni]))
            g=np.mean(val,0)*100
            for u in np.unique(groups):
                w=g[groups==u];j,f,m,t=w.mean(0)
                gates.append(dict(panel=panel,fold=fold,unit=int(u),n=len(w),method=name,realized=j,unavoidable=f,possible=m,uniform=t))
    return gates
def out(path,rows):
    with (OUT/path).open('w')as fh:
        w=csv.DictWriter(fh,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    check=brute();(OUT/'uniform_check.json').write_text(json.dumps(check));print(check)
    import pandas as pd
    raw=sum([calc(d,f)for d in ['Fresh','Newsite']for f in ['eth','hotel','univ','zara1','zara2']],[])
    out('prefix_rates_by_unit.csv',raw)
    df=pd.DataFrame(raw).groupby(['panel','unit','method'],as_index=False).mean(numeric_only=True)
    ref=pd.read_csv(D/'analysis/test_rates.csv').query('subset=="primary"')
    rows=[]
    for panel,z in df.groupby('panel'):
        d={k:t.sort_values('unit')for k,t in z.groupby('method')}
        h=d['HYPER_FPS'];n=h.n.to_numpy()
        count=np.random.default_rng(17029).multinomial(len(h),np.full(len(h),1/len(h)),20000)
        w=count*n;w=w/w.sum(1,keepdims=True)
        for name,t in d.items():
            vals={k:np.average(t[k],weights=n)for k in ['realized','unavoidable','possible','uniform']}
            r=ref[(ref.dataset==panel)&(ref.method==name)].iloc[0]
            assert np.isclose(vals['realized'],r.pct10) and np.isclose(vals['unavoidable'],r.forced)
            dt=(t.uniform-t.realized).to_numpy()
            lo,hi=np.quantile(w@dt,[.025,.975])
            x=dict(panel=panel,method=name,**vals,tail_gain=np.average(dt,weights=n),lo=lo,hi=hi)
            if name=='fixedguard':
                for k in ['unavoidable','possible','uniform']:assert np.allclose(t[k],h[k])
            rows.append(x)
    print(pd.DataFrame(rows).round(4).to_string(index=False));out('prefix_rates.csv',rows)
if __name__=='__main__':main()
