from fetch import *
import re,json
from collections import Counter,defaultdict
def lines(name):
    with zipfile.ZipFile(P/Path(name).name) as z:
        fs=[e for e in z.infolist() if not e.is_dir() and e.filename.endswith('.txt') and '__MACOSX' not in e.filename]
        assert len(fs)==1,fs
        f=fs[0]
        assert f.file_size<270000000
        with z.open(f) as stream:
            yield from stream

def match(day,steps=8):
    assert steps in (8,20)
    log,archive=source(day)
    frames={};invalid=None;section=-1;m=t=-1
    for line in lines(log):
        if line.startswith(b'BEGIN'):
            section+=1;m=t=-1
        elif line.startswith(b'F '):
            _,a,b=line.split()
            i=int(a); j=int(b)
            if i<m or j<t:section+=1
            m,t=i,j
        elif b':' in line[:6]:
            fields=line.split(None,4);x=int(fields[2]);y=int(fields[3])
            q=m,x,y
            if q in frames:frames[q]=None
            else:frames[q]=section,t
    n=unmatched=kept=matched=0;result=[]
    for raw in lines(archive):
        if b'TRACK.' not in raw:continue
        key=int(raw.split(b'=',1)[0].split(b'.')[-1].lstrip(b'R'))
        triples=re.findall(rb'\[\s*(\d+)\s+(\d+)\s+(\d+)\s*\]',raw)
        assert len(triples)==raw.count(b'[')-1,raw[:125]
        n+=1
        series={}
        for x,y,m in triples:
            xy=int(x),int(y)
            v=frames.get((int(m),)+xy)
            if v is None:unmatched+=1;continue
            matched+=1
            series.setdefault(v,xy)
        for section,t in sorted(series):
            if all((section,t+j*4) in series for j in range(20)):
                result.append((key,section,t,[series[section,t+j*4]for j in range(steps)]))
                kept+=1
                break
    print(day,n,matched,unmatched,kept,flush=True)
    assert len(set(k for k,sec,t,path in result))==len(result)
    return result,(day,n,matched,unmatched,kept)
if __name__=='__main__':match('Jul01')
