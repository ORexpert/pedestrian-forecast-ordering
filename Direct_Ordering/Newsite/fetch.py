"""Public archive downloads with pinned hashes. No archive paths are extracted."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import time, hashlib
D=Path(__file__).resolve().parent
P=D/'private'
ROOT='https://ped.fz-juelich.de/experiments/2013.06.19_Duesseldorf_Messe_BaSiGo/data/'
series=('2013bidirectional','2013crossing_90')
files=[(s,f'{s}_trajectories_h5.zip') for s in series]
def digest(f):
    with f.open('rb') as reader:
        return hashlib.file_digest(reader,'sha256').hexdigest()
def fetch(line):
    h,k=line.split('  ')
    name=next(s for s in series if k.startswith(s+'_'))
    f=P/k
    if not f.exists():
        tmp=P/(k+'.tmp')
        for i in range(3):
            try:
                with urlopen(ROOT+name+'/'+k,timeout=120) as r,tmp.open('wb') as w:
                    while buf:=r.read(2**20):w.write(buf)
                assert digest(tmp)==h
                tmp.replace(f)
                break
            except (OSError,AssertionError):
                if i==2:raise
                time.sleep(i+1)
    assert h==digest(f)
    return f'{k} {f.stat().st_size}'
if __name__=='__main__':
    assert __debug__
    P.mkdir(mode=0o700,exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        print(*ex.map(fetch,(D/'source.sha256').read_text().splitlines()),sep='\n')
