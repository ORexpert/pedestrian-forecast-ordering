"""Recalculate the exact suffix probabilities and paired changes in a scratch copy."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

root = Path(__file__).resolve().parent
article = root / 'IVC_Direct_Manuscript'
if not __debug__:
    raise RuntimeError('Run without -O')
with tempfile.TemporaryDirectory() as folder:
    base = Path(folder)
    output = base / article.name
    (output / 'tools').mkdir(parents=True)
    (output / 'facts').mkdir()
    shutil.copytree(root / 'candidate_metrics', base / 'candidate_metrics')
    shutil.copytree(root / 'Direct_Ordering/analysis', base / 'Direct_Ordering/analysis')
    for script in ['tools/completions.py', 'facts/completion_audit.py', 'facts/transition.py']:
        shutil.copy2(article / script, output / script)
        subprocess.run([sys.executable, '-B', str(output / script)], check=True,
                       env={**os.environ, 'OPENBLAS_NUM_THREADS':'1'}, stdout=subprocess.DEVNULL)
    for name in ['prefix_rates_by_unit.csv', 'prefix_rates.csv', 'transition_groups.csv', 'transition.csv']:
        a, b = [pd.read_csv(parent / 'facts' / name) for parent in [article, output]]
        pd.testing.assert_frame_equal(a,b,atol=1.e-10, rtol=1.e-10)
        print('PASS', name, len(a), 'rows')
    audit = json.loads((output / 'facts/completion_audit.json').read_text())
    assert audit['values'] == 1795500 and audit['group_rates_checked'] == 1800
    print('PASS. Forward and reverse recursions agree on',audit['values'],'rank calculations.')
