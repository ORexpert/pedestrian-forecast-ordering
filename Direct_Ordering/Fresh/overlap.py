"""Compare source content, raw track signatures and observation windows across dates."""
from fetch import D,P,digest,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,re,numpy as np
def probe(file):
    parent,name,sha=file
    path=parent/'private'/name
    assert digest(path)==sha
    tracks=set();raw=hashlib.sha256();begins=[]
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==1
        with z.open(z.namelist()[0]) as f:
            if name.startswith('tracks'):
                for line in f:
                    raw.update(line)
                    if b'TRACK.' in line:
                        triples=re.findall(rb'\[\s*(\d+)\s+(\d+)\s+(\d+)\s*\]',line)
                        if len(triples)>=20:
                            tracks.add(hashlib.sha256(np.asarray(triples,dtype='<i8').tobytes()).digest())
            else:
                for line in f:
                    raw.update(line)
                    if line.startswith(b'BEGIN'):begins.append(int(line.split()[-1]))
    return sha,raw.hexdigest(),tracks,set(begins)
def collect(parent):
    entries=[]
    for line in (parent/'source.sha256').read_text().splitlines():
        sha,name=line.split()
        entries.append((parent,name,sha))
    z=set();u=set();t=set();b=set();r=s=0
    with ProcessPoolExecutor(4) as ex:
        for zipped,unpacked,tracks,begins in ex.map(probe,entries):
            assert zipped not in z and unpacked not in u
            r+=len(t&tracks);s+=len(b&begins)
            z.add(zipped);u.add(unpacked);t.update(tracks);b.update(begins)
    return dict(zip_files=z,unpacked_files=u,track_sequences=t,recording_starts=b),dict(zip_files=0,unpacked_files=0,track_sequences=r,recording_starts=s)
if __name__=='__main__':
    def windows(p):
        h=np.load(p/'private'/'observations.npy',allow_pickle=False)
        return {hashlib.sha256(row.tobytes()).digest()for row in h}
    b,internal=collect(D)
    b['observed_unrotated']=windows(D)
    report={'repeated_on_later_fresh_days':internal}
    for name in ('Independent','October','Winter','Temporal'):
        prev=D.parents[1]/('Robust_Ordering' if name=='Temporal' else 'Stable_Ordering')/name
        a,_=collect(prev)
        a['observed_unrotated']=windows(prev)
        summary={k:dict(earlier=len(a[k]),fresh=len(b[k]),overlap=len(a[k]&b[k]))for k in a}
        report[name]=summary
        assert not any(s['overlap'] for s in summary.values()), (name, summary)
    print(report)
    (D/'overlap.json').write_text(json.dumps(report,indent=2)+'\n')
