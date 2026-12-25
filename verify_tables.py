"""Rebuild twelve numeric table fragments and verify two exact algorithms."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np

R = Path(__file__).resolve().parent
M = R / 'IVC_Direct_Manuscript'
sys.path.insert(0, str(M / 'facts'))
sys.path.insert(0, str(M / 'tools'))
from completion_audit import exhaustive
from completions import brute


def compare_check(name, current, expected):
    if current.keys() != expected.keys():
        raise ValueError(name)
    for k, v in current.items():
        if isinstance(v, int):
            assert v == expected[k], name
        else:
            assert abs(v) < 1.e-12 and abs(expected[k]) < 1.e-12, name
    print(name, current)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / M.name
        (target / 'tools').mkdir(parents=True)
        (target / 'facts').mkdir()
        (target / 'paper/Main').mkdir(parents=True)
        (target / 'supplement').mkdir()
        shutil.copy2(M / 'tools/tables.py', target / 'tools')
        shutil.copy2(M / 'facts/prefix_rates.csv', target / 'facts')
        shutil.copytree(R / 'Direct_Ordering/analysis', Path(work) / 'Direct_Ordering/analysis')
        subprocess.run([sys.executable, '-B', str(target / 'tools/tables.py')], check=True)
        produced = sorted(f.relative_to(target) for f in target.rglob('*.tex'))
        assert len(produced) == 12
        for f in produced:
            assert (target / f).read_bytes() == (M / f).read_bytes(), str(f)
        print('PASS. Four main and eight additional tables reproduce byte for byte.')
    compare_check('All initial sets', exhaustive(),
                  json.loads((M / 'facts/completion_audit.json').read_text())['exhaustive'])
    compare_check('All relevant suffixes', brute(),
                  json.loads((M / 'facts/uniform_check.json').read_text()))
