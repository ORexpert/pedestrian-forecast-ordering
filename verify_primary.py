"""Rebuild the IVC held-out comparisons from published per-group observations.

Run python verify_primary.py in a repository checkout with NumPy installed.
This independent check reads CSV files only. It does not load checkpoints or
require trajectories. The original aggregation code is Direct_Ordering/code/report.py.
"""

from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "Direct_Ordering"
FACTS = ROOT / "IVC_Direct_Manuscript/facts"
FOLDS = ("eth", "hotel", "univ", "zara1", "zara2")
SEEDS = ("17", "31", "43")
METRICS = "pct10 C F A C5 F5 A5 C20 F20 A20".split()
FPS = "HYPER_FPS"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0, equal_nan=False)


def check_record(record, **values):
    for name, value in values.items():
        match(value, float(record[name]))


def panel(name, windows, groups, expected):
    # report.py treats unit labels as strings. This affects finite bootstrap draws.
    units = sorted(str(i) for i in range(groups))
    keys = [(fold, unit) for fold in FOLDS for unit in units]
    rows = {}
    for fold in FOLDS:
        for row in read(STUDY / f"results/test_{name}_{fold}.csv"):
            if row["subset"] != "primary":
                continue
            key = (fold, row["unit"], row["method"])
            require((row["dataset"], row["fold"]) == (name, fold) and key not in rows, key)
            rows[key] = row

    n = np.array([int(rows[FOLDS[0], u, FPS]["n"]) for u in units])
    require(n.sum() == windows and n.min() > 0, name)
    # Each tensor is indexed by seed, predictor fit, recording group and metric.
    def rates(method):
        versions = [FPS] if method == FPS else [f"{method}.free.{s}" for s in SEEDS]
        samples = [rows[f, u, v] for v in versions for f, u in keys]
        match([int(r["n"]) for r in samples], np.tile(n, 5 * len(versions)))
        x = np.array([[float(r[k]) for k in METRICS] for r in samples])
        x = x.reshape(len(versions), 5, groups, len(METRICS))
        counts = x[..., 0] * n / 100
        match(counts, counts.round())
        x[..., 0] = counts.round() * 100 / n
        return x

    a = {m: rates(m) for m in (FPS, "guard", "sharedOff", "fixedguard", "fixedsharedOff")}
    for m, v in a.items():
        # At twenty candidates, every order yields the same three errors.
        match(v[..., -3:] - a[FPS][..., -3:], 0)
        if m.startswith("fixed"):
            match(v[..., 4:7] - a[FPS][..., 4:7], 0)

    counts = np.random.default_rng(17029).multinomial(groups, np.full(groups, 1 / groups), 20000)
    boot = counts * n
    boot = boot / boot.sum(axis=1, keepdims=True)
    print(f"{name}   {windows:,} windows   {groups} recording groups")
    contrasts = [(FPS, "guard"), ("sharedOff", "guard"),
                 (FPS, "fixedguard"), ("fixedsharedOff", "fixedguard")]
    for i, (ref, method) in enumerate(contrasts):
        diff = a[ref] - a[method]
        d = diff.mean(axis=(0, 1))
        point = n @ d / windows
        seeds = diff[..., 0].mean(axis=1) @ n / windows
        alpha = 0.05 / 4 if i < 2 else 0.05
        lo, hi = np.quantile(boot @ d[:, 0], [alpha / 2, 1 - alpha / 2])
        path = "locked_tests" if i < 2 else "test_effects"
        record, = [r for r in read(STUDY / f"analysis/{path}.csv")
                   if (r["dataset"], r["subset"], r["reference"], r["method"])
                   == (name, "primary", ref, method)]
        check_record(record, gain=point[0], seed17=seeds[0], seed31=seeds[1], seed43=seeds[2],
                     equal=d[:, 0].mean(), nbetter=(d[:, 0] > 1e-10).sum(),
                     ref=a[ref][..., 0].mean(axis=(0, 1)) @ n / windows,
                     ours=a[method][..., 0].mean(axis=(0, 1)) @ n / windows,
                     C_mm=point[1] * 1000, F_mm=point[2] * 1000, A_mm=point[3] * 1000)
        suffix = "9875" if i < 2 else ""
        check_record(record, **{"lo" + suffix: lo, "hi" + suffix: hi})
        match(np.round([point[0], lo, hi], 2), expected[i])
        if i == 0:
            require(np.all(diff[..., 0] @ n > 0), "A fit and seed pair lost against FPS")
        print(f"  {ref:14s} - {method:10s} {point[0]:+.4f} pp  "
              f"{100*(1-alpha):g}% CI [{lo:.4f}, {hi:.4f}]   seeds {seeds.round(4)}")

    prefix = {(r["fold"], r["unit"], r["method"]): r
              for r in read(FACTS / "prefix_rates_by_unit.csv") if r["panel"] == name}
    for m in (FPS, "fixedguard", "guard", "sharedOff"):
        fields = ("realized", "unavoidable", "possible", "uniform")
        x = np.array([[float(prefix[f, u, m][k]) for k in fields] for f, u in keys])
        match(x[:, 0], a[m][..., 0].mean(axis=0).ravel())
        if m == FPS:
            initial = x[:, 1:]
        if m == "fixedguard":
            match(x[:, 1:], initial)
        v = np.average(x, axis=0, weights=np.tile(n, 5))
        row, = [r for r in read(FACTS / "prefix_rates.csv") if r["panel"] == name and r["method"] == m]
        check_record(row, **dict(zip(fields, v)), tail_gain=v[3]-v[0])

    flips = [r for r in read(FACTS / "transition_groups.csv") if r["dataset"] == name]
    for label, (ref, method) in zip(("HYPER", "sharedOff", "fixedvsHYPER"), contrasts):
        entries = {(r["seed"], r["fold"], r["unit"]): r for r in flips if r["ref"] == label}
        cells = [entries[s, f, u] for s in SEEDS for f, u in keys]
        change = [int(r["gone"]) - int(r["new"]) for r in cells]
        match(change, ((a[ref] - a[method])[..., 0] * n / 100).ravel())
        row, = [r for r in read(FACTS / "transition.csv") if r["dataset"] == name and r["ref"] == label]
        check_record(row, **{k: sum(int(r[k]) for r in cells) for k in ("n", "gone", "new", "gone_C5_up10")})

    replay = [r for r in read(ROOT / "HYPER_Selector_Check/summary.csv") if r["panel"] == name]
    require(sorted(r["fold"] for r in replay) == sorted(FOLDS), name)
    for row in replay:
        check_record(row, n=windows, score_ties=0, fps_ties=0, order_mismatch=0)


if __name__ == "__main__":
    panel("Fresh", 4518, 21, [(1.79, 1.44, 2.21), (1.37, 1.13, 1.64),
                             (0.40, 0.14, 0.64), (0.36, 0.26, 0.49)])
    panel("Newsite", 13437, 39, [(2.73, 2.39, 3.17), (1.09, 0.90, 1.29),
                                (1.00, 0.84, 1.18), (0.41, 0.29, 0.53)])
    print("PASS. Four primary contrasts and four fixed-prefix contrasts match the manuscript.")
    print("The prefix, transition and FPS replay summaries agree with the archived group data.")
