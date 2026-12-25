"""Validate frame cadence and cut one clip per run-local trajectory."""
import io, json, zipfile
import h5py
import numpy as np
from fetch import files, P

def extract(args):
    n,steps=args
    series,archive=files[n]
    configs=json.loads((P/(series+'_metadata.json')).read_text())['experiment']
    assert configs['locations'][0]['city']=='Düsseldorf'
    runs={r['run_name']:r for r in configs['run']}
    group_offset=0 if n==0 else 15
    tracks=[]; clips=[]
    with zipfile.ZipFile(P/archive) as z:
        for m in sorted(z.namelist()):
            name=m[:-3]
            assert m.endswith('.h5') and name in runs
            with h5py.File(io.BytesIO(z.read(m))) as f:
                t=f['trajectory']
                assert name==f.attrs['run_name'] and t.dtype.names==('id','frame','x','y','z')
                part=name.split('_')[-2]
                if part not in 'abc':
                    assert n==1 and t.attrs['fps']==16.
                    continue
                assert t.attrs['fps']==25.
                assert all('meter [m]' in t.attrs[k]for k in ('x','y'))
                rows=t[:]
            i=group_offset+len(clips)
            ids=rows['id'].astype(np.int64)
            frame=rows['frame'].astype(np.int64)
            assert np.all(np.diff(ids)>=0) and np.all(np.diff(frame)[np.diff(ids)==0]==1)
            assert all(np.isfinite(rows[k]).all()for k in ('x','y'))
            uniq,first,size=np.unique(ids,return_index=True,return_counts=True)
            count=0
            for pid,a in zip(uniq[size>=191],first[size>=191]):
                index=a+np.arange(steps)*10
                assert (frame[index]==frame[a]+10*np.arange(steps)).all()
                assert (ids[index]==pid).all()
                xy=np.column_stack([rows[k][index]for k in ('x','y')])
                tracks.append(((i,pid,frame[a]),xy))
                count+=1
            assert count>0
            clips.append(dict(group=i,scenario=n,series=series,run=name,variant=part,
                fps=25,positions=len(rows),tracks=len(uniq),eligible=count,short=len(uniq)-count))
    assert len(clips)==[15,24][n]
    return tracks,clips
