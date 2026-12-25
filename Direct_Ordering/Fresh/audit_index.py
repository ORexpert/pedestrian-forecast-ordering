"""Cross-check published track totals and track-point totals in daily filenames."""
import csv,json,re
from fetch import D,P,paired,source,base,digest,urlopen
index=P/'index.html'
if not index.exists():
    with urlopen(base,timeout=60)as f:index.write_bytes(f.read())
raw=index.read_text()
days=re.findall(r'tracks\.((?:Jul\d{2}|Aug01))\.zip',raw)
assert days==paired and len(set(days))==len(days)
actual={}
for fn in ['clips.csv','empty.csv']:
    with (D/fn).open()as f:
        for row in csv.DictReader(f):
            actual[row['clip']]=[int(row['source_tracks']),int(row['matched'])+int(row['unmatched'])]
deviations={}
for day in paired:
    t=next(line for line in raw.splitlines()if source(day)[1] in line)
    assert source(day)[0] in t
    counts=list(map(int,re.search(r'tracks\.[^<]+</a></td><td>(\d+)</td><td>(\d+)</td>',t).groups()))
    if actual[day]!=counts:
        deviations[day]={'listed_tracks_and_points':counts,'actual_tracks_and_points':actual[day]}
summary=dict(index_sha256=digest(index),listed_pairs=len(days),differences=deviations)
print(summary)
(D/'index_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
