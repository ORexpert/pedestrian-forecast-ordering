"""Cross-bank duplicate check based on the eight observed coordinates only."""
from fetch import D,P
import hashlib,json,numpy as np
def signatures(obs):
    assert obs.shape[1:]==(8,2) and np.isfinite(obs).all()
    a,b=np.triu_indices(8,1)
    values=np.linalg.norm(obs[:,a]-obs[:,b],axis=2)
    mm=np.rint(values*1000).astype('<i4')
    return {row.tobytes()for row in mm}
def main():
    new=np.load(P/'observations.npy',allow_pickle=False)
    q=signatures(new)
    root=D.parents[1]
    s=root/'Stable_Ordering'
    out={}
    def compare(k,h):
        t=signatures(h)
        out[k]=dict(rows=len(h),distinct=len(t),intersection=len(q&t))
    for src in sorted((s/'results').glob('bank_*.json')):
        info=json.loads(src.read_text())
        path=s/'local'/(src.stem[5:]+'.npz')
        with np.load(path,allow_pickle=False)as z:h=z['h']
        assert hashlib.sha256(np.ascontiguousarray(h).tobytes()).hexdigest()==info['h']
        compare(src.stem,h)
    assert len(out)==52
    for project,panels in [('Stable_Ordering',('Independent','October','Winter')),('Robust_Ordering',('Temporal','Site')),('Direct_Ordering',('Fresh',))]:
        for panel in panels:
            with np.load(root/project/panel/'banks/eth.npz',allow_pickle=False) as z:
                compare(panel,z['history'])
    total=sum(v['intersection'] for v in out.values())
    data=dict(n=len(new),distinct=len(q),sum_prior_intersections=total,prior_banks=out)
    (D/'overlap.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Within-set repeated signatures',len(new)-len(q),'Cross-set overlap sum',total,'across',len(out),'banks')
    assert total==0
if __name__=='__main__':main()
