from pathlib import Path
import numpy as np,sys,time,torch,json
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D/'selector'))
from select_order import select,anchors
rows=[]
for d,f in [(d,f)for f in ['eth','hotel','univ','zara1','zara2']for d in ['Fresh','Newsite']][int(sys.argv[1])::4]:
    with np.load(D/d/'banks'/f'{f}.npz')as z:x,h,s=[z[k].astype(float)for k in ['paths','history','scores']]
    with np.load(D/'local'/f'{d}_{f}_ref.npz')as ref:
        for k,o in anchors(x,s).items():assert np.array_equal(o,ref[k]),k
    with np.load(D/'local'/f'{d}_{f}_orders.npz')as expected:
        for seed in [17,31,43]:
            o=select(x,h,s,seed)
            dif=int(np.any(o!=expected[f'guard.free.{seed}'],axis=1).sum())
            print(d,f,seed,len(x),dif)
            rows.append(dict(dataset=d,fold=f,seed=seed,n=len(x),differences=dif))
(D/'checks'/('selector'+sys.argv[1]+'.json')).write_text(json.dumps(rows,indent=1))
