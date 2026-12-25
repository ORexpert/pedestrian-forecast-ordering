from fetch import *
from parse import match
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import csv, os, sys, json
pin=digest(D/'source.sha256')
FOLDS=('eth','hotel','univ','zara1','zara2')
def h(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(name,rows):
    with (D/name).open('w')as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def records(steps):
    sample=[];metadata=[];pts=[]
    with ProcessPoolExecutor(6) as ex:
        for i,(tracks,meta) in enumerate(ex.map(match,days,[steps]*len(days))):
            day,n,matched,unmatched,kept=meta
            metadata.append(dict(clip=day,group=i,source_tracks=n,matched=matched,unmatched=unmatched,eligible=kept))
            for key,section,t,xy in sorted(tracks):
                sample.append((i,key,section,t));pts.append(xy)
    assert len(sample)==4518
    return sample,metadata,np.asarray(pts,dtype=float)*0.0247
def run(mode):
    sample,metadata,past=records(8)
    n=len(sample)
    groups=np.array([r[0] for r in sample],dtype=np.int64)
    orig_hash=h(np.asarray(sample,dtype='<i8'))
    if mode=='prepare':
        save('clips.csv',metadata)
        assert past.shape==(4518,8,2)
        np.save(P/'observations.npy',past,allow_pickle=False)
        print('tracks',sum(r['source_tracks'] for r in metadata),'eligible',n,'nonempty clips',len(set(groups)),'max',max(np.bincount(groups)),'ids',orig_hash)
        return
    if mode!='assemble':raise ValueError(mode)
    rec=[]
    for s in FOLDS:
        stamp=json.loads((D/'logs'/f'{s}.json').read_text())
        assert stamp['n']==n and stamp['observations']==digest(P/'observations.npy')
        assert stamp['fold']==s and stamp['pred_sha256']==digest(P/f'{s}.npz')
        rec.append(stamp)
    past=np.load(P/'observations.npy',allow_pickle=False)
    keys,stats,xy=records(20)
    assert sample==keys and metadata==stats
    np.testing.assert_array_equal(xy[:,:8],past)
    sys.path.insert(0,str(Path(os.environ['W'])/'src'))
    from utils.data_process import rotate_trajectory
    rel=xy-xy[:,:1]
    rel[:,8:]-=rel[:,7:8]
    rot=rotate_trajectory(rel,sep=8)
    np.testing.assert_array_equal(rot[:,:8],rotate_trajectory(past-past[:,:1],sep=8))
    history=rot[:,:8]-rot[:,7:8]
    target=rot[:,8:].astype('float32').astype(float)
    assert np.isfinite(history).all() and np.isfinite(target).all()
    np.testing.assert_allclose(np.linalg.norm(target,axis=-1),np.linalg.norm(xy[:,8:]-xy[:,7:8],axis=-1),rtol=2e-7,atol=1e-7)
    block=np.arange(n,dtype=np.int64)
    (D/'banks').mkdir(exist_ok=True)
    for row in rec:
        s=row['fold']
        with np.load(P/f'{s}.npz',allow_pickle=False) as f:
            paths=f['paths'].astype(float);scores=f['scores'].astype(float)
        assert paths.shape==(n,20,12,2) and scores.shape==(n,20)
        bank=D/'banks'/f'{s}.npz'
        np.savez_compressed(bank.with_suffix('.tmp.npz'),history=history,target=target,paths=paths,scores=scores,group=groups,block=block)
        bank.with_suffix('.tmp.npz').replace(bank)
        row.update(source=pin,roster=orig_hash,n_groups=len(np.unique(groups)),bank_sha256=digest(bank),target=h(target),history=h(history),paths=h(paths),scores=h(scores),group=h(groups),block=h(block))
    save('inventory.csv',rec)
    print('Assembled',len(rec),'frozen predictions on',n,'common histories.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not run with -O')
    run(sys.argv[1])
