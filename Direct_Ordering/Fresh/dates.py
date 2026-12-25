"""Check calendar labels where a valid BEGIN exists and count repeated observations across days."""
from parse import lines
from fetch import D,P,paired,source,days
from datetime import datetime,timezone
import numpy as np,json,hashlib
report={}
for day in paired:
    first=next(line for line in lines(source(day)[0])if line.startswith(b'BEGIN'))
    epoch=int(first.split()[-1])
    dt=datetime.fromtimestamp(epoch,tz=timezone.utc).date()
    expected=('2010-07' if day[:3]=='Jul' else '2010-08')+'-'+day[3:]
    assert dt.isoformat()==expected
    report[day]=expected
groups=np.load(D/'banks/eth.npz',allow_pickle=False)['group']
h=np.load(P/'observations.npy',allow_pickle=False)
seen=set();dups=0
for i in range(len(days)):
    today={hashlib.sha256(row.tobytes()).digest()for row in h[groups==i]}
    assert today
    dups+=len(seen&today)
    seen.update(today)
(D/'dates.json').write_text(json.dumps(dict(first_recording_UTC_date=report,unverifiable=[],unrotated_history_count=len(seen),exact_history_repeats_between_dates=dups),indent=2)+'\n')
assert dups==0
jul30 = days.index('Jul30')
assert jul30 == 19
keep = groups != jul30
assert keep.sum()==4139
np.save(P/'without_jul30.npy',keep,allow_pickle=False)
