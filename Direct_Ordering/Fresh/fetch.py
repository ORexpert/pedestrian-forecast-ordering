"""Download the provider's July and August 1 daily M,T frame logs and tracks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, time, zipfile
from pathlib import Path
from urllib.request import urlopen
D=Path(__file__).resolve().parent
P=D/'private'
base='https://homepages.inf.ed.ac.uk/rbf/FORUMTRACKING/'
listed=['Jul01', 'Jul02', 'Jul04', 'Jul11', 'Jul12', 'Jul13', 'Jul14', 'Jul17', 'Jul18', 'Jul19', 'Jul20', 'Jul21', 'Jul22', 'Jul23', 'Jul25', 'Jul26', 'Jul27', 'Jul28', 'Jul29', 'Jul30', 'Aug01']
paired=listed
empty=[]
days=[d for d in paired if d not in empty]
def source(day):
    return 'DAYS/'+day[:3]+'.'+day[3:]+'.zip','SINGH/tracks.'+day+'.zip'
def digest(f):
    sha=hashlib.sha256()
    with f.open('rb')as s:
        while b:=s.read(4096*256):sha.update(b)
    return sha.hexdigest()
def fetch(name):
    dest=P/Path(name).name
    if not dest.exists():
        tmp=dest.with_suffix('.partial')
        for i in range(3):
            try:
                with urlopen(base+name,timeout=75)as response:
                    with tmp.open('wb')as f:
                        while v:=response.read(262144):f.write(v)
                assert zipfile.is_zipfile(tmp)
                tmp.replace(dest)
                break
            except (OSError,AssertionError):
                if i==2:
                    print('Could not obtain',name,flush=True)
                    raise
                time.sleep(2**i)
    print(name,dest.stat().st_size,flush=True)
    return digest(dest)+'  '+dest.name+'\n'
if __name__=='__main__':
    P.mkdir(exist_ok=True,mode=0o700)
    with ThreadPoolExecutor(7) as ex:
        hashes=''.join(ex.map(fetch,[f for d in paired for f in source(d)]))
    m=D/'source.sha256'
    if m.exists():assert hashes==m.read_text()
    else:m.write_text(hashes)
