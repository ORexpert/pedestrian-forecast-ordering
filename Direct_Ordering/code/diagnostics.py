from report import *
from math import comb
d=pd.read_csv(OUT/'test_effects.csv')
q=d.query('subset=="primary" and ((method=="guard" and reference in ["HYPER_FPS","sharedOff","off","nllsym","PairRelaxed","Score","MTR_NMS","box100sym"]) or (method=="fixedguard" and reference in ["HYPER_FPS","fixedsharedOff"]) or (method=="strongsym" and reference=="plainsym") or (method in ["graddirect","gradlow","gradmargin"] and reference=="gradoff"))').copy()
def p(v):
    n=int(v.nbetter+v.nworse)
    return min(1.,2*sum(comb(n,i) for i in range(min(int(v.nbetter),int(v.nworse))+1))/2**n)
q['two_sided_sign']=q.apply(p,axis=1)
saved(q,'diagnostics')
for k in ['seed17','seed31','seed43']:
    assert q[q.method.eq('guard')&q.reference.isin(['HYPER_FPS','sharedOff'])][k].min()>1.
print(q[q.reference.isin(['HYPER_FPS','sharedOff','plainsym'])][['dataset','method','reference','nbetter','nworse','two_sided_sign']].to_string(index=False))
