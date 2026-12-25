from pathlib import Path
import sys,tempfile,hashlib,json,shutil,subprocess,os
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
def check(p):
    for line in p.read_text().splitlines():
        sig,name=line.split(maxsplit=1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sig,name
check(root/'SHA256SUMS')
for f in ['decision','evaluation','networks','orders']:check(root/'plans'/(f+'.sha256'))
files=list((root/'results').glob('train_*.json'))
assert len(files)==30
for p in files:
    a=json.loads(p.read_text())
    assert a['hold'] not in a['counts'] and a['seed'] in [17,31,43]
    assert a['steps']==3600==a['trace'][-1][0] and np.isfinite(a['trace']).all()
    assert (root/'weights'/(p.stem[6:]+'.pt')).is_file()
n=0
for d in ['Fresh','Newsite']:
    a=json.loads((root/'validation'/('audit_'+d+'.json')).read_text())
    assert a['status']=='pass' and a['max_absolute_error']['pct10']==0
    n+=a['permutations']
assert n==9157050
rows=sum([json.loads(f.read_text())for f in (root/'checks').glob('selector?.json')],[])
assert len(rows)==30 and sum(v['n']for v in rows)==269325 and not sum(v['differences']for v in rows)
with tempfile.TemporaryDirectory()as td:
    t=Path(td)
    shutil.copytree(root/'code',t/'code');(t/'analysis').mkdir()
    shutil.copytree(root/'results',t/'results')
    for cmd in [['report.py','previous','dev','test'],['post_analysis.py'],['diagnostics.py']]:
        subprocess.run([sys.executable,'-B',str(t/'code'/cmd[0]),*cmd[1:]],env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},cwd=t,check=True,stdout=subprocess.DEVNULL)
    for p in (root/'analysis').glob('*.csv'):
        a,b=[pd.read_csv(r/p.name)for r in (root/'analysis',t/'analysis')]
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-8,rtol=1e-8)
    assert json.loads((t/'analysis/gates.json').read_text())==json.loads((root/'analysis/gates.json').read_text())
    q=pd.read_csv(t/'analysis/locked_tests.csv')
    assert len(q)==4 and q.passed.all()
    print(q[['dataset','reference','gain','lo9875','hi9875']].round(4).to_string(index=False))
print('Verified 30 training logs, 4 locked tests, aggregate tables and archived CPU/selector audits.')
