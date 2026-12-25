"""Check per-candidate losses and 102 policy permutations for each held-out panel.

The default runs entirely from public, coordinate-free metrics. --export accepts
an original local Direct_Ordering directory and is only for rebuilding the data.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from Direct_Ordering.validation import cpu

ROOT = Path(__file__).resolve().parent
D = ROOT / "Direct_Ordering"
OUTPUT = ROOT / "candidate_metrics"


def export(source, panel, fold):
    """Write only two scalar errors, a cluster index and verified permutations."""
    with (D / panel / 'inventory.csv').open() as f:
        ref = next(r for r in csv.DictReader(f) if r['fold'] == fold)
    bank = source / panel / 'banks' / (fold + '.npz')
    assert cpu.digest(bank) == ref['bank_sha256']
    n = int(ref['n'])
    orders, _ = cpu.read_orders(source, f'{panel}_{fold}', n)
    with np.load(bank, allow_pickle=False) as f:
        delta = f['paths'].astype(float) - f['target'][:, None].astype(float)
        unit = f['group'].astype(np.uint8)
        assert np.array_equal(unit, f['group'])
    errors = np.sqrt(delta[..., 0]**2 + delta[..., 1]**2)
    OUTPUT.mkdir(exist_ok=True)
    np.savez_compressed(OUTPUT / f'{panel}_{fold}.npz', ade=errors.mean(2),
                        fde=errors[:, :, -1], unit=unit, **orders)


def verify(panel, fold):
    stem = panel + '_' + fold
    expected = {}
    for label in ('ref', 'orders'):
        doc = json.loads((D / 'results' / f'{stem}_{label}.json').read_text())
        expected.update(doc['orders'])
    assert len(expected) == 102
    ref = cpu.read_primary(D / 'results' / f'test_{stem}.csv', panel, fold)
    with np.load(OUTPUT / (stem + '.npz'), allow_pickle=False) as data:
        assert len(data.files) == len(expected) + 3
        assert set(data.files) == {'ade', 'fde', 'unit'} | set(expected)
        unit, ade, fde = data['unit'], data['ade'], data['fde']
        n = {'Fresh': 4518, 'Newsite': 13437}[panel]
        assert ade.shape == fde.shape == (n, 20) and unit.shape == (n,)
        assert np.isfinite(ade).all() and np.isfinite(fde).all()
        assert (ade >= 0).all() and (fde >= 0).all()
        assert unit.dtype == np.uint8
        groups = {int(i): np.flatnonzero(unit == i) for i in np.unique(unit)}
        assert set(ref) == {(k, g) for k in expected for g in groups}
        largest = 0.
        for name, digest in expected.items():
            order = data[name]
            assert order.dtype == np.uint8 and order.shape == (n, 20)
            assert cpu.signature(order) == digest
            assert np.all(np.sort(order, axis=1) == np.arange(20))
            measured = cpu.evaluate(order, fde, ade)
            for u, ix in groups.items():
                count, target = ref[name, u]
                assert count == len(ix)
                diff = np.max(np.abs(measured[ix].mean(0) - target))
                assert diff < cpu.TOL, (panel, fold, name, u, diff)
                largest = max(largest, diff)
    print(f'{stem}: {n} windows, {len(ref)} group rows, max discrepancy {largest:.3g}', flush=True)
    return n * len(expected), len(ref)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export', type=Path, metavar='LOCAL_DIRECT_ORDERING')
    args = cli.parse_args()
    total = rows = 0
    for panel in cpu.PANELS:
        for fold in cpu.FOLDS:
            if args.export is not None:
                export(args.export, panel, fold)
            count, nr = verify(panel, fold)
            total += count
            rows += nr
    assert total == 9157050 and rows == 30600
    print(f'PASS. {total:,} permutations, {rows:,} recorded group rows, four metrics each.')
