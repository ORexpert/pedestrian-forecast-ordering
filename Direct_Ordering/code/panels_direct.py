from banks import folds,sha,names,write,read
from pathlib import Path
import numpy as np,csv,sys,hashlib
D=Path(__file__).resolve().parents[1]
S=D.parent/'Stable_Ordering'
R=D.parent/'Robust_Ordering'
panels=['Newsite','Fresh']
pairs=[(d,f)for f in folds for d in panels]
def read_new(d,f,truth=False):
    assert d in panels
    root=D/d
    with (root/'inventory.csv').open()as file:inv=next(row for row in csv.DictReader(file)if row['fold']==f)
    p=root/'banks'/f'{f}.npz'
    assert sha(p)==inv['bank_sha256']
    with np.load(p)as z:
        if truth:return z['target'].astype(float),z['group']
        return [z[k].astype(float)for k in ['paths','history','scores']]
def save_od(d,f,tag,obj):
    path=D/'local'/f'{d}_{f}_{tag}.npz'
    assert all((np.sort(o,1)==np.arange(20)).all()for o in obj.values())
    np.savez(path,**{k:o.astype(np.uint8)for k,o in obj.items()})
    write(D/'results'/f'{path.stem}.json',dict(sha=sha(path),n=len(next(iter(obj.values()))),count=len(obj),orders={k:hashlib.sha256(o.astype(np.uint8).tobytes()).hexdigest() for k,o in obj.items()}))
def load_od(d,f,tag):
    path=D/'local'/f'{d}_{f}_{tag}.npz'
    assert sha(path)==read(D/'results'/f'{path.stem}.json')['sha']
    with np.load(path)as z:return {k:z[k].astype('int64')for k in z}
def produce(d,f):
    from dut_input import refs_dut
    from serve import predict
    from external import extra
    x,h,s=read_new(d,f)
    refs=refs_dut(x,s,h)
    refs['PairRelaxed']=np.concatenate([predict('PairRelaxed',x[i:i+256],s[i:i+256],h[i:i+256])for i in range(0,len(x),256)])
    assert set(refs)==set(names)
    out=extra('ALL',x,h,s/s.sum(1,keepdims=True))
    save_od(d,f,'ref',{**refs,**{k:v for k,v in out.items() if k.split('.')[0] in ('box100sym','nllsym','plainsym','strongsym')}})
    print(d,f,'refs',len(x))
if __name__=='__main__':
    for d,f in pairs[int(sys.argv[1])::4]:produce(d,f)
