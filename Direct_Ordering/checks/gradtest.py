"""Check conditional coordinate gradient against explicit interval integration, no actual data."""
import json,torch,itertools,numpy as np,math
from pathlib import Path
from coordinate import gradient
g=np.random.default_rng(1185)
mx=0.;num=0;changes=0
for n in [6,8,20]:
    for m in range(15):
        v,no,f,a=g.normal(size=(4,n))
        a=np.abs(a);f=np.abs(f)
        if m%3==0:f[0]=f[1]
        sigma=.28+.72*g.random();lam=[0.,2.,.5][m%3]
        grad,*_=gradient(*[torch.tensor(x[None])for x in [v,f,a]],sigma,torch.tensor(no[None]),lam)
        z=v+no*sigma
        for i in range(n):
            rest=sorted([j for j in range(n)if j!=i],key=lambda j:-z[j])
            def loss(q):
                c=[];fs=[];aa=[]
                for k in range(5,n+1):
                    best=min(q[:k],key=lambda x:(f[x],x))
                    c.append(a[best]);fs.append(f[best]);aa.append(min(a[q[:k]]))
                return np.mean(c+fs+aa)+lam*any(c[j]-c[k]>.1 for k in range(len(c))for j in range(k+1,len(c)))
            val=np.array([loss(rest[:t]+[i]+rest[t:])for t in range(n)])
            def exp_loss(x):
                cdf=np.array([1]+[.5*(1+math.erf((z[j]-x)/sigma/math.sqrt(2)))for j in rest]+[0])
                return -np.diff(cdf)@val
            h=1e-5
            exact=(exp_loss(v[i]+h)-exp_loss(v[i]-h))/(2*h)
            changes+=abs(exact)>1.e-4;mx=max(mx,abs(exact-grad[0,i].item()));num+=1
print(mx,num,changes)
assert mx<1e-7
Path('checks/gradients.json').write_text(json.dumps(dict(tested=num,nontrivial=int(changes),max_abs_error=mx)))
