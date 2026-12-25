from report import *
def main():
    vals=pd.concat([pd.read_csv(p)for p in sorted((D/'results').glob('mechanism_*.csv'))])
    vals=vals[vals.method.str.contains('free')].copy()
    vals['method']=vals.method.str.split('.').str[0]
    z=vals.groupby(['dataset','method','unit'],as_index=False)[['n']+fields].mean()
    rows=[]
    for d,t in z.groupby('dataset'):
        q=t[t.method=='guard'].sort_values('unit')
        w=q.n.to_numpy()
        a=draws(len(q))*w
        a=a/a.sum(1,keepdims=True)
        for k,r in t.groupby('method'):
            if k=='guard':continue
            r=r.sort_values('unit')
            assert np.array_equal(r.unit,q.unit)
            dd=r[fields].to_numpy()-q[fields].to_numpy()
            v=np.average(dd,axis=0,weights=w)
            lo,hi=np.quantile(a@dd[:,0],[.025,.975])
            rows.append(dict(dataset=d,ref=k,gain=v[0],lo=lo,hi=hi,C_mm=v[3]*1000,F_mm=v[4]*1000,A_mm=v[5]*1000))
    z=pd.DataFrame(rows)
    print(z.round(4).to_string(index=False));saved(z,'cap_control')
    draws_data=pd.concat([pd.read_csv(p)for p in sorted((D/'results').glob('draw_*.csv'))])
    assert len(draws_data)==240
    table=draws_data.groupby(['dataset','group','ref'],as_index=False).agg(dict(n='sum',gain='mean',E_mm='mean',worse_E='sum',win='sum',lose='sum'))
    print(table.round(4).to_string(index=False));saved(table,'resampled')
    raw=pd.read_csv(OUT/'test_folds.csv')
    rows=[]
    for d,b in raw.groupby('dataset'):
        for fold,g in b.groupby('fold'):
            r=g.pivot(index='method',columns='seed',values='pct10')
            v=r.loc['guard'].dropna().to_numpy()
            for k in ['HYPER_FPS','sharedOff','Score','MTR_NMS','PairRelaxed','nllsym','box100sym']:
                delta=r.loc[k].dropna().to_numpy()-v
                rows.append(dict(dataset=d,fold=fold,ref=k,gain=delta.mean(),s17=delta[0],s31=delta[1],s43=delta[2]))
    tab=pd.DataFrame(rows);saved(tab,'fold_gain')
    print(tab.groupby('ref')[['s17','s31','s43']].min().round(3))
    a=pd.concat([pd.read_csv(OUT/(k+'_primary.csv')) for k in ['test','previous','dev']])
    q=a[a.reference.isin(['HYPER_FPS','Score','MTR_NMS','sharedOff','PairRelaxed','nllsym','off','box100sym'])][['dataset','predictor','n','groups','reference','ref','ours','gain','lo9875','hi9875','lo','hi','equal','C_mm','F_mm','A_mm','C5_mm','F5_mm','A5_mm','seed17','seed31','seed43','gain5','gain20']].copy()
    q.dataset=q.dataset.replace({'Fresh':'에든버러 7월~8월 1일','Newsite':'BaSiGo 뒤셀도르프','Temporal':'에든버러 5~6월','Site':'THÖR','DUT':'VCI-DUT'})
    q.reference=q.reference.replace({'HYPER_FPS':'HYPER-FPS 이식','Score':'원래 점수','MTR_NMS':'MTR-NMS 이식','sharedOff':'같은 순열 목록에서 급증 항 제거','off':'탐색까지 급증 항 제거','PairRelaxed':'기존 자체 PairRelaxed','nllsym':'TrajFlow 순위 손실 이식','box100sym':'기존 자체 box100sym'})
    q.columns=['자료','예측기','구간 수','묶음 수','비교 방법','비교 급증률 (%)','제안 급증률 (%)','개선 (%p)','98.75% 하한','98.75% 상한','95% 하한','95% 상한','묶음 균등 개선 (%p)','C 개선 (mm)','F 개선 (mm)','A 개선 (mm)','C5 개선 (mm)','F5 개선 (mm)','A5 개선 (mm)','시드 17 개선 (%p)','시드 31 개선 (%p)','시드 43 개선 (%p)','5cm 개선 (%p)','20cm 개선 (%p)']
    q.to_csv(OUT/'compare_ko.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
if __name__=='__main__':main()
