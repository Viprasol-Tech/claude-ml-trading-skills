#!/usr/bin/env python3
"""Purged k-fold and walk-forward splits with an embargo, for labels that span time.

Part of claude-ml-trading-skills by Viprasol Tech Private Limited.
Method: Lopez de Prado, Advances in Financial Machine Learning (2018), chapter 7.

A label built from returns over [t0, t1] leaks into any training sample whose
own [t0, t1] overlaps it. Plain KFold/shuffle ignores this and inflates scores.

  purging  - drop training samples whose [t0, t1] overlaps the test fold's span
  embargo  - also drop the `embargo` training samples that start right after
             the purge zone, i.e. the first samples whose t0 is past the test
             span (AFML snippet 7.2: the embargo comes on top of the purge)
  walk-forward - train only on samples that END before the test fold starts

Input CSV: t0, t1 per sample (ISO times or numbers), sorted by t0 (the
triple_barrier.py output works directly). Prints the folds; import
`purged_kfold` / `walk_forward` to use the indices in scikit-learn.

  python purged_cv.py labels.csv --folds 5 --embargo-pct 0.01
  python purged_cv.py labels.csv --folds 5 --walk-forward
  python purged_cv.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime


def _parse(x: str):
    x = x.strip()
    try:
        v = float(x)
    except ValueError:
        return datetime.fromisoformat(x.replace("Z", "+00:00"))
    if not math.isfinite(v):
        raise ValueError(f"non-finite time {x!r}")
    return v


def _check(t0: list, t1: list) -> None:
    if len(t0) != len(t1) or len(t0) == 0:
        raise ValueError("t0 and t1 must be non-empty and the same length")
    for v in list(t0) + list(t1):
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("t0/t1 contain NaN or infinity")
    for i, (a, b) in enumerate(zip(t0, t1)):
        if b < a:
            raise ValueError(f"sample {i}: t1 before t0")
    for i in range(1, len(t0)):
        if t0[i] < t0[i - 1]:
            raise ValueError(f"samples must be sorted by t0 (row {i})")


def _folds(n: int, k: int) -> list[range]:
    if not 2 <= k <= n:
        raise ValueError(f"need 2 <= folds <= samples ({n})")
    edges = [round(n * f / k) for f in range(k + 1)]
    return [range(edges[f], edges[f + 1]) for f in range(k)]


def purged_kfold(t0: list, t1: list, k: int = 5, embargo_pct: float = 0.01) -> list[tuple[list[int], list[int]]]:
    """Contiguous test folds; training = all other samples minus purged and embargoed ones.

    Accepts lists, numpy arrays or pandas Series (converted to positional lists).
    """
    t0, t1 = list(t0), list(t1)
    _check(t0, t1)
    n = len(t0)
    h = math.ceil(embargo_pct * n)
    out = []
    for test in _folds(n, k):
        start, end = t0[test.start], max(t1[i] for i in test)
        j = test.stop
        while j < n and t0[j] <= end:        # these overlap the test span: purged anyway
            j += 1
        embargo = range(j, min(n, j + h))    # the next h samples after the purge zone
        train = [i for i in range(n)
                 if i not in test
                 and not (t0[i] <= end and t1[i] >= start)       # overlaps the test span: purge
                 and i not in embargo]                           # just after the purge zone: embargo
        out.append((train, list(test)))
    return out


def walk_forward(t0: list, t1: list, k: int = 5, embargo_pct: float = 0.0) -> list[tuple[list[int], list[int]]]:
    """Expanding window: test folds 2..k; train on samples whose label ENDS before the test starts."""
    t0, t1 = list(t0), list(t1)
    _check(t0, t1)
    n = len(t0)
    h = math.ceil(embargo_pct * n)
    out = []
    for test in _folds(n, k)[1:]:
        start = t0[test.start]
        train = [i for i in range(test.start - h) if t1[i] < start] if test.start - h > 0 else []
        out.append((train, list(test)))
    return out


def leaks(t0: list, t1: list, train: list[int], test: list[int]) -> int:
    """Number of training samples whose span overlaps any test sample's span."""
    spans = [(t0[i], t1[i]) for i in test]
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    return sum(1 for i in train if t0[i] <= hi and t1[i] >= lo)


def _self_test() -> None:
    n, horizon = 100, 5
    t0 = list(range(n))
    t1 = [min(i + horizon, n - 1) for i in range(n)]
    for tr, te in purged_kfold(t0, t1, 5, 0.02):
        assert leaks(t0, t1, tr, te) == 0
        assert not set(tr) & set(te)
    # the embargo must remove samples beyond what purging removes, growing with embargo_pct
    sizes = [sum(len(tr) for tr, _ in purged_kfold(t0, t1, 5, e)) for e in (0.0, 0.01, 0.02, 0.05)]
    assert sizes[0] > sizes[1] > sizes[2] > sizes[3], sizes
    tr, te = purged_kfold(t0, t1, 5, 0.02)[1]                    # test 20..39, purge zone to 44
    assert 44 not in tr and 45 not in tr and 46 not in tr and 47 in tr, sorted(set(range(40, 50)) - set(tr))
    # plain k-fold WOULD leak: samples just before each test fold overlap it
    naive_train = [i for i in range(n) if not 40 <= i < 60]
    assert leaks(t0, t1, naive_train, list(range(40, 60))) > 0
    for tr, te in walk_forward(t0, t1, 5):
        assert leaks(t0, t1, tr, te) == 0 and (not tr or max(tr) < min(te))
    assert len(walk_forward(t0, t1, 5)) == 4
    # first fold: nothing before it to purge; training is everything after minus purge/embargo
    tr, te = purged_kfold(t0, t1, 5, 0.0)[0]
    assert te == list(range(0, 20)) and min(tr) == 25, min(tr)      # 20..24 start inside the test span (ends at 24): purged
    for bad in ((t0, t1[:-1]), ([2, 1], [3, 3]), ([1, 2], [0, 3]), ([0.0, 1.0], [float("nan"), 2.0])):
        try:
            purged_kfold(*bad, k=2)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("purged_cv self-test passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Purged k-fold / walk-forward splits with embargo")
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--embargo-pct", type=float, default=0.01, help="Embargo as a share of all samples")
    ap.add_argument("--walk-forward", action="store_true")
    ap.add_argument("--compare", action="store_true", help="Also show how many samples plain KFold would leak")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        _self_test()
        return 0
    if not a.csv:
        ap.print_help()
        return 2
    try:
        if not 0 <= a.embargo_pct < 0.5:
            raise ValueError("--embargo-pct must be between 0 and 0.5")
        with open(a.csv, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        t0 = [_parse(r["t0"]) for r in rows]
        t1 = [_parse(r["t1"]) for r in rows]
        splits = (walk_forward if a.walk_forward else purged_kfold)(t0, t1, a.folds, a.embargo_pct)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    n = len(t0)
    print(f"{n} samples, {len(splits)} folds ({'walk-forward' if a.walk_forward else 'purged k-fold'}, "
          f"embargo {math.ceil(a.embargo_pct * n)} samples)")
    for f, (tr, te) in enumerate(splits, start=1):
        removed = n - len(te) - len(tr) if not a.walk_forward else None
        extra = f", purged/embargoed {removed}" if removed is not None else ""
        naive = ""
        if a.compare:
            plain = [i for i in range(n) if i < te[0] or i > te[-1]]
            naive = f"  (plain KFold: {leaks(t0, t1, plain, te)} leaking)"
        print(f"fold {f}: test {te[0]}-{te[-1]} ({len(te)}), train {len(tr)}{extra}, leaks {leaks(t0, t1, tr, te)}{naive}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
