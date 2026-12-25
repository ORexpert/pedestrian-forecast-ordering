"""Independent NumPy audit of primary rows, after the external tests are unlocked."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANELS = ('Fresh', 'Newsite')
FOLDS = ('eth', 'hotel', 'univ', 'zara1', 'zara2')
FIELDS = ('pct10', 'C', 'F', 'A')
TOL = 1.e-10


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def signature(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def references(end, scores):
    """Return native probability order and farthest-first order, including exact ties."""
    n = len(end)
    rows = np.arange(n)
    native = np.broadcast_to(np.arange(20), scores.shape)
    ranked = np.lexsort((native, -scores), axis=1)
    # Recompute the nearest distances to the selected set at each step. argmax
    # scans candidates in native order, including coincident endpoints.
    delta = end[:, :, None] - end[:, None, :]
    dist = np.sqrt(np.square(delta).sum(axis=-1))
    chosen = np.zeros((n, 20), dtype=bool)
    fps = np.empty_like(ranked)
    fps[:, 0] = ranked[:, 0]
    for k in range(1, 20):
        chosen[rows, fps[:, k - 1]] = True
        near = dist[rows[:, None], fps[:, :k]].min(axis=1)
        near[chosen] = -1.
        fps[:, k] = near.argmax(axis=1)
    return dict(Score=ranked, HYPER_FPS=fps)


def evaluate(order, fde, ade):
    """Keep each prefix's lexicographic minimum (FDE, native ID) directly."""
    n = len(order)
    rows = np.arange(n)
    best = order[:, 0].copy()
    min_ade = ade[rows, best]
    c = np.empty((n, 16))
    fsum, asum = np.zeros(n), np.zeros(n)
    for k in range(1, 20):
        item = order[:, k]
        new, old = fde[rows, item], fde[rows, best]
        change = (new < old) | ((new == old) & (item < best))
        best[change] = item[change]
        min_ade = np.minimum(min_ade, ade[rows, item])
        if k >= 4:
            c[:, k - 4] = ade[rows, best]
            fsum += fde[rows, best]
            asum += min_ade
    assert np.array_equal(best, fde.argmin(axis=1))
    assert np.array_equal(min_ade, ade.min(axis=1))
    # For each earlier budget, compare the greatest C at a strictly later one.
    later = np.maximum.accumulate(c[:, :0:-1], axis=1)[:, ::-1]
    jump = ((later - c[:, :-1]) > 0.10).any(axis=1)
    return np.column_stack((100. * jump, c.mean(1), fsum / 16, asum / 16))


def read_primary(path, panel, fold):
    cells = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'subset', 'method', 'unit', 'n', *FIELDS}
        assert required.issubset(reader.fieldnames), (path.name, 'missing columns')
        assert len(set(reader.fieldnames)) == len(reader.fieldnames), 'duplicate header'
        for row in reader:
            if row['subset'] != 'primary':
                continue
            if row.get('fold') in FOLDS:
                assert row['fold'] == fold
            if row.get('dataset') in PANELS:
                assert row['dataset'] == panel
            key = row['method'], int(row['unit'])
            assert key not in cells, (path.name, 'duplicate', key)
            cells[key] = int(row['n']), np.array([float(row[m]) for m in FIELDS])
    assert cells, (path.name, 'empty primary table')
    return cells


def read_orders(root, stem, n):
    orders, hashes = {}, {}
    for kind in ('ref', 'orders'):
        name = f'{stem}_{kind}'
        archive = root / 'local' / f'{name}.npz'
        manifest = root / 'results' / f'{name}.json'
        meta = json.loads(manifest.read_text())
        hashes[kind] = digest(archive)
        assert meta['sha'] == hashes[kind] and meta['n'] == n, name
        with np.load(archive, allow_pickle=False) as data:
            assert len(data.files) == meta['count'] == len(meta['orders']) > 0
            assert set(data.files) == set(meta['orders'])
            for method in data.files:
                arr = data[method]
                assert arr.shape == (n, 20) and np.issubdtype(arr.dtype, np.integer)
                assert (np.sort(arr, axis=1) == np.arange(20)).all(), (name, method, 'permutation')
                assert signature(arr.astype(np.uint8, copy=False)) == meta['orders'][method]
                if method in orders:
                    assert np.array_equal(orders[method], arr), (name, method, 'conflict')
                else:
                    orders[method] = arr
    return orders, hashes


def audit(root, panel):
    folder = root / panel
    with (folder / 'inventory.csv').open(newline='') as f:
        records = list(csv.DictReader(f))
    inv = {r['fold']: r for r in records}
    assert len(records) == len(FOLDS) and set(inv) == set(FOLDS)
    files, methods, roster = {}, None, None
    errors = np.zeros(len(FIELDS))
    perms = cells = 0
    for fold in FOLDS:
        stem = f'{panel}_{fold}'
        entry = inv[fold]
        n = int(entry['n'])
        bank = folder / 'banks' / f'{fold}.npz'
        table = root / 'results' / f'test_{stem}.csv'
        orders, files[fold] = read_orders(root, stem, n)
        if methods is None:
            methods = set(orders)
        assert set(orders) == methods, (stem, 'method coverage across folds')
        files[fold].update(bank=digest(bank), table=digest(table))
        assert files[fold]['bank'] == entry['bank_sha256']
        with np.load(bank, allow_pickle=False) as z:
            fields = ('paths', 'scores', 'group', 'block', 'history', 'target')
            x, s, g, block, hist, y = arrays = [z[k] for k in fields]
            assert all(entry[k] == signature(a) for k, a in zip(fields, arrays))
            assert all(np.isfinite(a).all() for a in arrays)
        shared = tuple(entry[k] for k in ('group', 'block', 'history', 'target', 'roster'))
        if roster is None:
            roster = shared
        assert roster == shared, (stem, 'different window keys across fits')
        assert x.shape == (n, 20, 12, 2) and y.shape == (n, 12, 2)
        assert s.shape == (n, 20) and hist.shape == (n, 8, 2)
        assert g.shape == (n,) and np.issubdtype(g.dtype, np.integer)
        assert np.array_equal(block, np.arange(n))
        for label, expected in references(x[:, :, -1].astype(float), s.astype(float)).items():
            assert np.array_equal(orders[label], expected), (stem, label, 'selector disagreement')
        delta = x.astype(float) - y[:, None].astype(float)
        d = np.sqrt(delta[..., 0]**2 + delta[..., 1]**2)
        fde, ade = d[:, :, -1], d.mean(axis=2)
        groups = {int(i): np.flatnonzero(g == i) for i in np.unique(g)}
        assert len(groups) == int(entry['n_groups'])
        csv_rows = read_primary(table, panel, fold)
        assert set(csv_rows) == {(m, u) for m in methods for u in groups}, (stem, 'table coverage')
        for method, order in orders.items():
            values = evaluate(order, fde, ade)
            for unit, ids in groups.items():
                size, logged = csv_rows[method, unit]
                assert size == len(ids), (stem, method, unit, 'group count')
                diff = np.abs(values[ids].mean(axis=0) - logged)
                assert (diff <= TOL).all(), (stem, method, unit, dict(zip(FIELDS, diff)))
                errors = np.maximum(errors, diff)
                cells += 1
            perms += n
    return dict(panel=panel, status='pass', folds=len(FOLDS), units_per_fold=len(groups),
                windows_per_fold=n, methods=len(methods), permutations=perms,
                baseline_permutations=2 * n * len(FOLDS), primary_rows=cells,
                tolerance=TOL, max_absolute_error=dict(zip(FIELDS, errors.tolist())),
                sha256=files, code_sha256=digest(Path(__file__)))


def self_test():
    # Synthetic arrays only. The native ID must win regardless of admission order.
    order = np.tile(np.arange(19, -1, -1), (4, 1))
    fde = np.ones_like(order, dtype=float)
    ade = np.zeros_like(fde)
    ade[0] = np.arange(20, 0, -1)
    ade[1, 0] = .10
    ade[2, 0] = np.nextafter(.10, 1.)
    ade[3, 13:15] = [.12, .06]  # Nonadjacent rise followed by a full recovery.
    result = evaluate(order, fde, ade)
    assert np.array_equal(result[:, 0], [100, 0, 100, 100])
    assert np.array_equal(result[0], [100, 12.5, 1., 1.])
    end = np.zeros((2, 20, 2))
    end[1, :4, 0] = [0., -4., 4., 1.]
    scores = np.zeros((2, 20))
    scores[0, [4, 8]] = 1.
    refs = references(end, scores)
    assert list(refs['Score'][0, :3]) == [4, 8, 0]
    assert list(refs['HYPER_FPS'][0, :3]) == [4, 0, 1]
    assert list(refs['HYPER_FPS'][1, :4]) == [0, 1, 2, 3]
    assert (np.sort(refs['HYPER_FPS'], 1) == np.arange(20)).all()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O. Verification requires assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='Synthetic data only')
    parser.add_argument('--panel', choices=PANELS)
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print('Synthetic checks passed')
    else:
        panels = (args.panel,) if args.panel else PANELS
        for panel in panels:
            for fold in FOLDS:
                p = ROOT / 'results' / f'test_{panel}_{fold}.csv'
                if not p.is_file():
                    raise FileNotFoundError(f'Run after scoring. Missing {p.name}')
        for panel in panels:
            report = audit(ROOT, panel)
            target = HERE / f'audit_{panel}.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            tmp.replace(target)
            print(panel, 'passed', report['permutations'], 'orders,', report['primary_rows'], 'rows')
