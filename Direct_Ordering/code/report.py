import numpy as np,pandas as pd,json,sys,itertools
from pathlib import Path
from functools import lru_cache
D=Path(__file__).resolve().parents[1]
OUT=D/'analysis'
G=['dataset','predictor','subset']
fields=['pct10','pct5','pct20','C','F','A','C5','F5','A5','C20','F20','A20','forced','peak']
def saved(df,file):df.to_csv(OUT/(file+'.csv'),index=False,float_format='%.12g')
def tables(stage):
    files=sorted((D/'results').glob(stage+'_*.csv'))
    assert len(files)==dict(dev=52,previous=10,test=10)[stage]
    raw=pd.concat([pd.read_csv(f,dtype={'unit':str})for f in files],ignore_index=True)
    keys=raw.method.str.split('.')
    raw['seed']=keys.str[2].fillna('ref')
    raw['method']=keys.str[0]
    assert not raw.duplicated(G+['run','fold','unit','method','seed']).any()
    if stage=='test':
        assert raw.groupby(G+['unit','method','seed']).size().eq(5).all()
        assert raw.groupby(G+['unit']).n.nunique().max()==1
        c=raw.query('subset=="primary"').copy()
        c['hits']=c.n*c.pct10*.01
        s=c.groupby(['dataset','method','fold','seed'],as_index=False)[['hits','n']].sum()
        s['pct10']=s.hits/s.n*100
        saved(s,'test_folds')
    assert raw.groupby(G+['unit']).n.nunique().max()==1
    agg=raw.groupby(G+['unit','method','seed'],as_index=False)[['n']+fields].mean()
    saved(agg,stage+'_seeds')
    return agg
@lru_cache(None)
def draws(k):
    if k<=6:return np.array([np.bincount(line,minlength=k)for line in itertools.product(range(k),repeat=k)])
    return np.random.default_rng(17029).multinomial(k,np.full(k,1/k),20000)
def comparisons(by):
    for k in sorted(by):
        if k!='guard':yield 'guard',k
    for c in ['jump','off','sharedJump','sharedOff','fixedguard','gradoff','graddirect','gradlow','gradmargin','strongsym','plainsym','learnGuard','heavy','light','strict','delta','zero']:
        if c in by:yield c,'HYPER_FPS'
    for k,r in [('jump','off'),('sharedJump','sharedOff'),('fixedguard','fixedsharedOff'),('fixedsharedJump','fixedsharedOff'),('sharedJump','sharedTerminal'),('sharedJump','sharedPeak'),('jump','terminal'),('jump','peak'),('motionguard','motionsharedOff'),('learnguard','learnsharedOff'),('strongsym','plainsym'),('graddirect','gradoff'),('gradlow','gradoff'),('gradmargin','gradoff'),('graddirect','gradmargin')]:
        if k in by and r in by:yield k,r
def estimate(stage):
    z=tables(stage);rows=[];rates=[]
    for vals,b in z.groupby(G):
        meta=dict(zip(G,vals))
        a=b[b.method=='Score'].sort_values('unit');units=list(a.unit);n=a.n.to_numpy()
        assert len(n)==len(set(units))
        M=draws(len(n))
        wt=n if vals[0]not in ('ETH_UCY','JRDB')else np.ones(len(n))
        W=M*wt[None,:];W=W/W.sum(1,keepdims=True)
        by={}
        meta.update(groups=len(n),n=int(n.sum()/(5 if vals[0].startswith('VRU')else 1)))
        for key,v in b.groupby('method'):
            arr=[]
            for seed,w in v.groupby('seed'):
                u=w.sort_values('unit')
                assert list(u.unit)==units and np.array_equal(u.n,n)
                arr.append(u[fields].to_numpy())
            assert len(arr)==(1 if key in ['Previous','Proposed','PairRelaxed','Score','HYPER_FPS','MTR_NMS']else 3)
            by[key]=np.stack(arr)
            rates.append(dict(meta,method=key,**dict(zip(fields,np.average(by[key].mean(0),axis=0,weights=wt)))))
        for key,r in comparisons(by):
            arr=by[r]-by[key]
            assert arr.shape[0]==3
            sd=np.average(arr[:,:,0],axis=1,weights=wt)
            d=arr.mean(0)
            delta=np.average(d,axis=0,weights=wt)
            assert np.max(np.abs(d[:,9:12]))<1e-8
            v=W@d[:,[0,3,4,5]]
            q=np.quantile(v,[.00625,.0125,.025,.975,.9875,.99375],axis=0)
            loo=(delta[0]*wt.sum()-d[:,0]*wt)/(wt.sum()-wt)
            x=np.average(by[key].mean(0)[:,0],weights=wt)
            rows.append(dict(meta,method=key,reference=r,ref=x+delta[0],ours=x,gain=delta[0],
                lo=q[2,0],hi=q[3,0],lo975=q[1,0],hi975=q[4,0],lo9875=q[0,0],hi9875=q[5,0],
                equal=d[:,0].mean(),loo_min=loo.min(),loo_max=loo.max(),
                nbetter=int((d[:,0]>1e-10).sum()),nworse=int((d[:,0]<-1e-10).sum()),
                seed17=sd[0],seed31=sd[1],seed43=sd[2],gain5=delta[1],gain20=delta[2],
                **{fields[p]+'_mm':1000*delta[p]for p in range(3,9)},
                **{fields[p]+k+'_mm':1000*q[h,j]for j,p in enumerate([0,3,4,5])if j for h,k in [(2,'_lo'),(3,'_hi')]},
                forced_gain=delta[12],nonforced_gain=delta[0]-delta[12],peak_mm=delta[13]*1000,
                joint=bool(delta[3:6].min()>=-1.e-10 and delta[0]>0),target=bool(delta[0]>=1),
                passed=bool(q[0,0]>0 and d[:,0].mean()>0 and sd.min()>0 and (r!='HYPER_FPS' or delta[3:6].min()>=-1e-10))))
    t=pd.DataFrame(rows);saved(t,stage+'_effects');saved(pd.DataFrame(rates),stage+'_rates')
    main=t[(t.method=='guard')&(t.subset=='primary')];saved(main,stage+'_primary')
    print(main[main.reference.isin(['HYPER_FPS','sharedOff','Score','MTR_NMS'])][['dataset','predictor','reference','ref','ours','gain','lo9875','hi9875','equal','C_mm','F_mm','A_mm','passed']].round(3).to_string(index=False))
    if stage=='test':
        q=main[main.reference.isin(['HYPER_FPS','sharedOff'])]
        assert len(q)==4
        saved(q,'locked_tests')
        (OUT/'gates.json').write_text(json.dumps({d:{r:bool(g.passed.iloc[0])for r,g in v.groupby('reference')} for d,v in q.groupby('dataset')},indent=1))
    if stage=='dev':
        a=main[main.dataset.isin(['ETH_UCY','JRDB','SDD'])]
        assert a.groupby('reference').size().eq(7).all()
        saved(a.groupby('reference')[['gain','C_mm','F_mm','A_mm','seed17','seed31','seed43']].mean().reset_index(),'seven')
    return main
if __name__=='__main__':
    for stage in sys.argv[1:]:estimate(stage)
