from pathlib import Path
import numpy as np,csv
root=Path(__file__).resolve().parents[1]/'Direct_Ordering'
rows=[]
for panel in ['Fresh','Newsite']:
 for fold in ['eth','hotel','univ','zara1','zara2']:
  with np.load(root/panel/'banks'/f'{fold}.npz') as z:x,s,y=[z[k].astype(float)for k in ('paths','scores','target')]
  with np.load(root/'local'/f'{panel}_{fold}_ref.npz')as z:expected=z['HYPER_FPS']
  with np.load(root/'local'/f'{panel}_{fold}_orders.npz')as z:ours=[z[f'guard.free.{j}']for j in [17,31,43]]
  n=len(x);ix=np.arange(n);e=x[:,:,-1]
  near=np.full_like(s,np.inf)
  t0=(s==s.max(1,keepdims=True)).sum(1)>1
  td=np.zeros(n,bool);fps=[];rev=[]
  for step in range(20):
   w=near if step else s
   if step:td|=(w==w.max(1,keepdims=True)).sum(1)>1
   pick=w.argmax(1)
   fps.append(pick)
   near=np.minimum(near,np.linalg.norm(e-e[ix,pick][:,None],axis=-1))
   near[ix,pick]=-1
  order=np.stack(fps,axis=1)
  assert np.array_equal(order,expected)
  dist=np.linalg.norm(x-y[:,None],axis=3)
  a=dist.mean(-1);f=dist[:,:,-1]
  def eval6(o):
   mask=np.zeros_like(f,dtype=bool);mask[ix[:,None],o[:,:6]]=True
   p=np.where(mask,f,np.inf).argmin(1)
   return np.array([a[ix,p].mean(),f[ix,p].mean(),np.where(mask,a,np.inf).min(1).mean()])
  diff=(eval6(order)-np.mean([eval6(k)for k in ours],0))*1000
  rows.append(dict(panel=panel,fold=fold,n=n,score_ties=int(t0.sum()),fps_ties=int(td.sum()),order_mismatch=0,C6_gain_mm=diff[0],F6_gain_mm=diff[1],A6_gain_mm=diff[2]))
 print(panel,sum(q['n'] for q in rows[-5:]),sum(q['score_ties'] for q in rows[-5:]),sum(q['fps_ties']for q in rows[-5:]),[np.mean([q[k]for q in rows[-5:]])for k in ['C6_gain_mm','F6_gain_mm','A6_gain_mm']])
with Path(__file__).with_name('summary.csv').open('w')as fd:
 w=csv.DictWriter(fd,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
