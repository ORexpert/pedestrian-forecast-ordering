"""A supplementary roster check for distinct observation histories and exact duplicates."""
import json, numpy as np
from concurrent.futures import ProcessPoolExecutor
from parse import match
from fetch import D,P,days,digest
import csv
def masks(steps):
    seen=set()
    keep=[]
    with ProcessPoolExecutor(6) as ex:
        for i,(records,_) in enumerate(ex.map(match,days,[steps]*len(days))):
            for key,section,t,xy in sorted(records):
                k=(i,section,t,tuple(xy))
                keep.append(k not in seen)
                seen.add(k)
    return np.asarray(keep)
if __name__=='__main__':
    # The sensitivity mask depends on observations only, conditional on membership.
    # Never consult model scores, forecasts or errors.
    keep=masks(8)
    assert len(keep)==4518 and keep.sum()==4238
    file=P/'unique_history.npy'
    np.save(file,keep,allow_pickle=False)
    # Diagnostic count only, computed after writing the observation mask.
    full=masks(20)
    assert (keep<=full).all() and full.sum()>=keep.sum()
    report=dict(tracked_keys=len(keep),unique_observed=int(keep.sum()),unique_full=int(full.sum()),
        duplicate_observed=int((~keep).sum()),duplicate_full=int((~full).sum()),mask_digest=digest(file))
    print(report)
    (D/'duplicates.json').write_text(json.dumps(report,indent=2)+'\n')
