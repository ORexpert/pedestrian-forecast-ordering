"""Independently associate track coordinates with detector timestamps and project positions."""
import csv,json,hashlib,collections,zipfile,re
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from fetch import P,D,days,source,digest

def rebuild(params):
    i,day=params
    names=source(day)
    # For each track point, store references to its matching detector entries
    # both based on frame number and, as a sanity check, raw elapsed decisecond.
    points={}
    hits=collections.defaultdict(list)
    timehits=set()
    with zipfile.ZipFile(P/Path(names[1]).name) as z:
        for line in z.open(z.namelist()[0]):
            s=line.decode().strip()
            if not s.startswith('TRACK.'):continue
            label,rows=s.split('=')
            key=int(label.split('.')[-1].lstrip('R'))
            triples=[tuple(map(int,r.strip(' []').split()))for r in rows.split(';') if r.strip(' []')]
            points[key]=[(m,x,y)for x,y,m in triples]
            for p in points[key]:hits[p]
    sec=-1;last=(-1,-1)
    with zipfile.ZipFile(P/Path(names[0]).name) as z:
        for line in z.open(z.namelist()[0]):
            if line.startswith(b'BEGIN'):
                sec+=1;last=(-1,-1)
            elif line.startswith(b'F '):
                _,m,t=line.split()
                m,t=int(m),int(t)
                if m<last[0] or t<last[1]:sec+=1
                last=m,t
            else:
                vals=line.split(maxsplit=4)
                if len(vals)<4:continue
                x,y=int(vals[2]),int(vals[3])
                if (m,x,y)in hits:hits[m,x,y].append((sec,t))
                if (t,x,y)in hits:timehits.add((t,x,y))
    keys=[];xy=[];matched=alt=available=0
    for key in sorted(points):
        samples={}
        for point in points[key]:
            available+=1
            if point in timehits:alt+=1
            if len(hits[point])!=1:continue
            matched+=1
            sec,t=hits[point][0]
            samples.setdefault((sec,t),point[1:])
        # Build consecutive runs within each section and decisecond phase.
        lengths={};candidates=[]
        for sec,t in sorted(samples):
            lengths[(sec,t)]=1+lengths.get((sec,t-4),0)
            if lengths[sec,t]>=20:candidates.append((sec,t-76))
        if candidates:
            sec,start=min(candidates)
            keys.append((i,key,sec,start))
            times=np.arange(start,start+77,4)
            assert len(times)==20 and times[7]<times[8]
            xy.append([samples[sec,t] for t in times])
    return keys,xy,available,matched,alt

def check():
    assert __debug__
    for line in (D/'source.sha256').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert expected==digest(P/name)
    out=[];track_keys=[];available=matched=alt=0
    with ProcessPoolExecutor(6) as ex:
        for keys,xy,n,h,b in ex.map(rebuild,enumerate(days)):
            track_keys.extend(keys);out.extend(xy);available+=n;matched+=h;alt+=b
    groups=[k[0] for k in track_keys]
    assert len(out)==len(set(track_keys))==4518 and matched==available-98 and alt<matched/5
    x=np.stack(out)*24.7/1000
    past=np.load(P/'observations.npy',allow_pickle=False)
    assert np.allclose(past,x[:,:8],atol=1.e-12,rtol=0.)
    e=x[:,7]-x[:,0]
    norm=np.linalg.norm(e,axis=-1,keepdims=True)
    direction=np.divide(e,norm,out=np.tile([1.,0.],(len(x),1)),where=norm>0)
    R=np.stack([direction,direction[:,::-1]*[-1,1]],axis=2)
    mapped=(x-x[:,7:8])@R
    summaries=[]
    old=None
    with (D/'inventory.csv').open()as f:rows=list(csv.DictReader(f))
    assert [r['fold']for r in rows]==['eth','hotel','univ','zara1','zara2']
    for row in rows:
        name=row['fold']
        save=P/f'{name}.npz';bank=D/'banks'/f'{name}.npz'
        assert row['pred_sha256']==digest(save) and row['bank_sha256']==digest(bank)
        assert row['observations']==digest(P/'observations.npy')
        assert row['roster']==hashlib.sha256(np.asarray(track_keys,dtype='<i8').tobytes()).hexdigest()
        with np.load(save,allow_pickle=False)as original,np.load(bank,allow_pickle=False)as data:
            for k in ('scores','paths'):assert np.array_equal(data[k],original[k])
            assert all(hashlib.sha256(data[k].tobytes()).hexdigest()==row[k]for k in data.files)
            assert np.array_equal(data['group'],groups)
            assert np.array_equal(data['block'],np.arange(len(groups)))
            err=np.max(np.abs(mapped[:,:8]-data['history']))
            err_fut=np.max(np.abs(mapped[:,8:]-data['target']))
            assert err<1e-10 and np.allclose(mapped[:,8:],data['target'],rtol=1.e-7,atol=1.e-7)
            common=tuple(row[k] for k in ('group','block','history','target'))
            if old:assert common==old
            old=common
            summaries.append(name)
    report=dict(fits=summaries,track_points=available,matching_member_frame_M=matched,matching_elapsed_T=alt,eligible=len(out),groups=len(set(groups)),n_forecasts=len(out)*len(summaries),
       max_observation_conversion_abs_m=float(abs(past-x[:,:8]).max()),max_history_transform_abs_m=err,max_target_transform_abs_m=err_fut,unchanged_predictions=True)
    (D/'checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':check()
