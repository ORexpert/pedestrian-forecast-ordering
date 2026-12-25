"""Validate all saved rows against the second (text) data release independently."""
import csv, json, hashlib, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from fetch import P, D, digest

def rebuild(item):
    i,file=item
    with zipfile.ZipFile(P/(file+'_trajectories_txt.zip')) as z:
        runs=[k for k in sorted(z.namelist()) if k.split('_')[-2] in ('a','b','c')]
        assert len(runs)==[15,24][i]
        for k in runs:
            raw=np.loadtxt(z.open(k))
            idx=np.flatnonzero(np.r_[True,raw[1:,0]!=raw[:-1,0]])
            lasts=np.r_[idx[1:]-1,len(raw)-1]
            assert len(set(raw[idx,0]))==len(idx)
            assert np.array_equal(raw[lasts,1]-raw[idx,1],lasts-idx)
            assert np.isfinite(raw).all()
            ids=idx[lasts-idx>=190]
            q=raw[ids[:,None]+np.arange(0,191,10)]
            assert np.all(q[:,:,0]==q[:,0:1,0])
            assert np.all(np.diff(q[:,:,1],axis=1)==10)
            yield k[:-4],len(raw),len(idx),q[:,0,:2].astype(np.int64),q[:,:,2:4]/100.
def full(item):return list(rebuild(item))
def h(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
    assert __debug__
    for line in (D/'source.sha256').read_text().splitlines():
        expected,k=line.split('  ')
        assert digest(P/k)==expected
    with (D/'clips.csv').open() as fd:clips=list(csv.DictReader(fd))
    with (D/'inventory.csv').open() as fd:runs=list(csv.DictReader(fd))
    assert [r['fold'] for r in runs]==['eth','hotel','univ','zara1','zara2']
    with ProcessPoolExecutor(2) as pool:
        table=sum(pool.map(full,enumerate(('2013bidirectional','2013crossing_90'))),[])
    assert len(clips)==len(table)==39
    keys=[];data=[]
    for i,(name,poses,total,labels,positions) in enumerate(table):
        row=clips[i]
        assert row['run']==name and int(row['positions'])==poses and total==int(row['tracks'])
        assert int(row['eligible'])==len(labels) and int(row['short'])==total-len(labels)
        assert int(row['group'])==i and int(row['scenario'])==int(i>=15)
        keys.extend((i,p,t)for p,t in labels)
        data.append(positions)
    x=np.concatenate(data)
    n=len(x)
    keys=np.asarray(keys,dtype='<i8')
    assert len(np.unique(keys[:,:2],axis=0))==n
    s=np.load(P/'scenario.npy',allow_pickle=False)
    past=np.load(P/'observations.npy',allow_pickle=False)
    assert np.array_equal(s,(keys[:,0]>=15).astype(np.int64))
    assert np.array_equal(past,x[:,:8])
    e=x[:,7]-x[:,0]
    norm=np.linalg.norm(e,axis=-1,keepdims=True)
    direction=np.divide(e,norm,out=np.tile([1.,0.],(n,1)),where=norm>0)
    R=np.stack([direction,direction[:,::-1]*[-1,1]],axis=2)
    mapped=(x-x[:,7:8])@R
    for r in runs:
        f=r['fold']
        bank=D/'banks'/f'{f}.npz'
        raw=P/f'{f}.npz'
        assert r['roster']==h(keys) and r['bank_sha256']==digest(bank) and r['pred_sha256']==digest(raw)
        assert r['observations']==digest(P/'observations.npy')
        with np.load(bank,allow_pickle=False)as b,np.load(raw,allow_pickle=False)as a:
            assert np.array_equal(b['group'],keys[:,0]) and np.array_equal(b['block'],np.arange(n))
            for k in ('paths','scores'):assert np.array_equal(a[k],b[k])
            for k in b:assert h(b[k])==r[k]
            hdiff=float(np.max(np.abs(mapped[:,:8]-b['history'])))
            tdiff=float(np.max(np.abs(mapped[:,8:]-b['target'])))
            assert hdiff<1e-10 and np.allclose(mapped[:,8:],b['target'],rtol=1.e-7,atol=1.e-7)
    for k in ('history','target','block','group'):
        assert len(set(r[k]for r in runs))==1
    report=dict(eligible=n,distinct_histories=len(np.unique(past,axis=0)),distinct_windows=len(np.unique(x,axis=0)),
        groups=len(clips),by_scenario=np.bincount(s).tolist(),scenario=digest(P/'scenario.npy'),
        groups_by_scenario=[15,24],min_cluster=int(np.min(np.bincount(keys[:,0]))),max_cluster=int(np.max(np.bincount(keys[:,0]))),
        short_tracks=sum(int(r['short']) for r in clips),original_positions=sum(int(r['positions'])for r in clips),
        fits=[r['fold'] for r in runs],n_forecasts=n*len(runs),max_history_transform_abs_m=hdiff,
        max_target_transform_abs_m=tdiff,unchanged_predictions=True,same_roster=True)
    (D/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
