"""Post-hoc decomposition of removed vs new jumps using already fixed candidate orders."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
D=P.parents[1]/'Direct_Ordering'
rows=[]
for d in ['Fresh','Newsite']:
    for fold in ['eth','hotel','univ','zara1','zara2']:
        archive=D.parent/'candidate_metrics'/f'{d}_{fold}.npz'
        with np.load(archive,allow_pickle=False) as z:
            a, fde, groups = z['ade'], z['fde'], z['unit'].astype(int)
        ids=fde.argsort(kind='stable');r=ids.argsort();row=np.arange(len(groups))[:,None]
        def trace(o):
            k=np.minimum.accumulate(r[row,o],axis=1)[:,4:]
            c=a[row,ids[row,k]]
            return c,(c-np.minimum.accumulate(c,1)).max(1)>.1
        with np.load(archive,allow_pickle=False)as z:base=trace(z['HYPER_FPS'])
        with np.load(archive,allow_pickle=False)as z:
            for seed in [17,31,43]:
                guard=trace(z[f'guard.free.{seed}'])
                tail=trace(z[f'fixedguard.free.{seed}'])
                off=trace(z[f'sharedOff.free.{seed}'])
                for label,method,reference in [('HYPER',guard,base),('sharedOff',guard,off),('fixedvsHYPER',tail,base)]:
                    c,j=method;b,j0=reference
                    gone=j0&~j;new=~j0&j
                    for g in np.unique(groups):
                        m=groups==g
                        rows.append(dict(dataset=d,fold=fold,unit=g,seed=seed,ref=label,n=m.sum(),gone=(gone&m).sum(),new=(new&m).sum(),gone_C5_no_worse=(gone&m&(c[:,0]<=b[:,0]+1.e-12)).sum(),gone_C5_up10=(gone&m&(c[:,0]-b[:,0]>.10)).sum(),gone_mean_no_worse=(gone&m&(c.mean(1)<=b.mean(1)+1.e-12)).sum(),gone_every_no_worse=(gone&m&(c<=b+1.e-12).all(1)).sum(),gone_no10all=(gone&m&((c-b)<=.10).all(1)).sum()))
t=pd.DataFrame(rows)
t.to_csv(P/'transition_groups.csv',index=False)
v=t.drop(columns=['fold','unit','seed']).groupby(['dataset','ref']).sum()
for key in ['gone_C5_no_worse','gone_C5_up10','gone_mean_no_worse','gone_every_no_worse','gone_no10all']:
    v[key+'_pct']=v[key]/v.gone*100
v['gone_p']=100*v.gone/v.n
v['new_p']=100*v.new/v.n
v['net']=v.gone_p-v.new_p
v['net_excluding_C5_up10']=100*(v.gone-v.gone_C5_up10-v.new)/v.n
v.to_csv(P/'transition.csv')
print(v.round(3).to_string())
