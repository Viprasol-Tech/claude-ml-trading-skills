#!/usr/bin/env python3
"""Triple-barrier labels with volatility-scaled barriers and sample uniqueness weights.

Part of claude-ml-trading-skills by Viprasol Tech Private Limited.
Method: Lopez de Prado, Advances in Financial Machine Learning (2018), chapters 3-4.

For each event bar t0 (every --step bars) on a long position:
  upper barrier = close * (1 + pt * vol),  lower = close * (1 - sl * vol)
  vertical barrier = t0 + horizon bars
  label = +1 if the upper barrier is touched first, -1 if the lower is, else 0
          (or the sign of the return at the vertical barrier with --sign-at-expiry)
vol is an exponentially weighted std of close-to-close returns known AT t0
(no future data). It is a ONE-BAR volatility: over a 20-bar horizon, barriers
of 2 x vol are hit early and the time limit rarely binds; use --scale-horizon
(vol x sqrt(horizon)) when the time limit should matter. --side short and a
`side` column (meta-labeling a primary signal) are supported; --meta gives 1/0
labels. `ret` is the trade's return at the barrier (or the close at the time
limit); with close-only data a gap through the stop fills at the close.
Events whose time limit runs past the end of the data are all dropped, so the
tail is not biased towards barrier hits. With high/low columns, touches are checked intrabar; when one
bar touches both barriers the label is -1 (stop assumed first: conservative).

Each label spans [t0, t1]; overlapping spans share information, so the tool
also outputs average uniqueness (chapter 4) to use as sample weights, and t1
for purged cross-validation (see purged-cv).

  python triple_barrier.py prices.csv --horizon 20 --pt 2 --sl 2 --span 50 > labels.csv
  python triple_barrier.py --self-test

prices.csv: time, close[, high, low] in time order.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys


def ewm_vol(closes: list[float], span: int) -> list[float | None]:
    """EW std of returns using data up to and including each bar (None until warm)."""
    alpha = 2 / (span + 1)
    out: list[float | None] = [None]
    mean = var = 0.0
    for i in range(1, len(closes)):
        r = closes[i] / closes[i - 1] - 1
        if i == 1:
            mean, var = r, 0.0
        else:
            d = r - mean
            mean += alpha * d
            var = (1 - alpha) * (var + alpha * d * d)
        out.append(math.sqrt(var) if i >= span else None)
    return out


def label(rows: list[dict], horizon: int, pt: float, sl: float, span: int, step: int = 1,
          sign_at_expiry: bool = False, min_vol: float = 1e-6, side: int = 1,
          scale_horizon: bool = False, meta: bool = False) -> list[dict]:
    """Triple-barrier labels for a position of `side` (+1 long, -1 short).

    A row's optional "side" field overrides `side` (0 = no event there): use it for
    meta-labeling a primary model's signals. Labels are in the trade's terms: +1 =
    profit-take first, -1 = stop first, 0 = time limit (or the trade's return sign
    with sign_at_expiry). With meta=True labels are 1 (profit-take first) or 0.
    `ret` is the trade's return at the exit: the barrier level for barrier exits,
    the close at the time limit.
    """
    closes = [r["close"] for r in rows]
    vol = ewm_vol(closes, span)
    n = len(rows)
    events = []
    for i in range(0, n - 1, step):
        s_i = rows[i].get("side", side)
        if s_i == 0:
            continue
        if i + horizon > n - 1:
            break                           # time limit beyond the data: label unknown (also for barrier hits)
        v = vol[i]
        if v is None or v < min_vol:
            continue
        w = v * math.sqrt(horizon) if scale_horizon else v
        p0 = closes[i]
        if s_i > 0:
            take, stop = p0 * (1 + pt * w), p0 * (1 - sl * w)
        else:
            take, stop = p0 * (1 - pt * w), p0 * (1 + sl * w)
        lab, j_end, exit_px = None, i + horizon, None
        for j in range(i + 1, i + horizon + 1):
            hi = rows[j].get("high", closes[j])
            lo = rows[j].get("low", closes[j])
            hit_take = hi >= take if s_i > 0 else lo <= take
            hit_stop = lo <= stop if s_i > 0 else hi >= stop
            if hit_stop:                    # both on one bar: stop first (conservative)
                lab, j_end = -1, j
                gap = closes[j] < stop if s_i > 0 else closes[j] > stop
                exit_px = closes[j] if gap and "high" not in rows[j] else stop   # close-only data: gap fills at close
                break
            if hit_take:
                lab, j_end = 1, j
                exit_px = take if "high" in rows[j] else min(closes[j], take) if s_i > 0 else max(closes[j], take)
                break
        if lab is None:
            exit_px = closes[j_end]
            r = s_i * (exit_px / p0 - 1)
            lab = (1 if r > 0 else -1 if r < 0 else 0) if sign_at_expiry else 0
        ret = s_i * (exit_px / p0 - 1)
        events.append({"i0": i, "i1": j_end, "t0": rows[i]["time"], "t1": rows[j_end]["time"],
                       "side": s_i, "label": (1 if lab == 1 else 0) if meta else lab,
                       "ret": ret, "vol": v})
    add_uniqueness(events, n)
    return events


def add_uniqueness(events: list[dict], n_bars: int) -> None:
    """Average uniqueness: mean over the label's bars of 1 / (number of labels alive on that bar)."""
    conc = [0] * n_bars
    for e in events:
        for b in range(e["i0"], e["i1"] + 1):
            conc[b] += 1
    for e in events:
        span = range(e["i0"], e["i1"] + 1)
        e["uniqueness"] = sum(1 / conc[b] for b in span) / len(span)


def load(path: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for n, r in enumerate(csv.DictReader(fh), start=2):
            try:
                row = {"time": r["time"].strip(), "close": float(r["close"])}
                if (r.get("side") or "").strip():
                    sd = int(r["side"])
                    if sd not in (-1, 0, 1):
                        raise ValueError("side must be -1, 0 or 1")
                    row["side"] = sd
                for k in ("high", "low"):
                    if (r.get(k) or "").strip():
                        row[k] = float(r[k])
                if not all(math.isfinite(v) and v > 0 for k, v in row.items() if k not in ("time", "side")):
                    raise ValueError("prices must be positive and finite")
            except (KeyError, ValueError) as exc:
                raise ValueError(f"line {n}: {exc}") from None
            rows.append(row)
    return rows


def flat_walk(n: int, seed: int = 4) -> list[dict]:
    import random
    rng = random.Random(seed)
    p, out = 100.0, []
    for k in range(n):
        p *= math.exp(rng.gauss(0, 0.01))
        out.append({"time": str(k), "close": p})
    return out


def _self_test() -> None:
    # flat then a jump: an event at the start gets +1 when the jump crosses the upper barrier
    closes = [100 * (1.001 if k % 2 else 0.999) ** 1 for k in range(60)]
    rows = [{"time": str(k), "close": c} for k, c in enumerate(closes)]
    rows += [{"time": str(60 + k), "close": 105.0} for k in range(5)]
    ev = label(rows, horizon=10, pt=2, sl=2, span=20)
    up = [e for e in ev if e["i0"] >= 50]          # their time limits include the jump at bar 60
    assert up and all(e["label"] == 1 for e in up), up[:3]
    # no lookahead: vol at t0 uses returns up to t0 only
    v1 = ewm_vol(closes, 20)
    v2 = ewm_vol(closes + [1000.0], 20)
    assert v1 == v2[:len(v1)]
    # both barriers on one bar -> -1 (conservative)
    rows2 = [{"time": str(k), "close": 100.0 + (0.1 if k % 2 else -0.1)} for k in range(30)]
    rows2.append({"time": "30", "close": 100.0, "high": 200.0, "low": 1.0})
    ev2 = label(rows2, horizon=3, pt=5, sl=5, span=10)
    assert any(e["i1"] == 30 and e["label"] == -1 for e in ev2), ev2[-3:]
    # ret is the barrier return on a barrier exit, not the touch bar's close
    rows3 = [{"time": str(k), "close": 100.0 + (0.1 if k % 2 else -0.1)} for k in range(30)]
    rows3.append({"time": "30", "close": 105.0, "high": 106.0, "low": 99.5})
    rows3 += [{"time": str(31 + k), "close": 105.0} for k in range(5)]
    e = [x for x in label(rows3, horizon=3, pt=1, sl=50, span=10) if x["i1"] == 30][0]
    assert e["label"] == 1 and abs(e["ret"] - 1 * e["vol"]) < 1e-12, e
    # short side: a fall is a profit-take; meta labels are 1/0
    down = [{"time": str(k), "close": 100.0 + (0.1 if k % 2 else -0.1)} for k in range(30)]
    down += [{"time": str(30 + k), "close": 90.0} for k in range(5)]
    es = [x for x in label(down, horizon=3, pt=2, sl=2, span=10, side=-1) if x["i1"] == 30]
    assert es and all(x["label"] == 1 and x["ret"] > 0 for x in es), es
    em = label(down, horizon=3, pt=2, sl=2, span=10, side=1, meta=True)
    assert {x["label"] for x in em} <= {0, 1} and any(x["label"] == 0 for x in em)
    # per-row side column: 0 = no event
    sided = [dict(r, side=(1 if k == 25 else 0)) for k, r in enumerate(down)]
    assert [x["i0"] for x in label(sided, horizon=3, pt=2, sl=2, span=10)] == [25]
    # vol x sqrt(horizon) widens the barriers
    w1 = label(flat_walk(400), 20, 2, 2, 20)
    w2 = label(flat_walk(400), 20, 2, 2, 20, scale_horizon=True)
    assert sum(e["label"] == 0 for e in w2) > sum(e["label"] == 0 for e in w1)
    # vertical barrier: 0, or the sign at expiry; events whose horizon runs past the data are dropped
    flat = [{"time": str(k), "close": 100.0 + 0.01 * (k % 2)} for k in range(40)]
    ev3 = label(flat, horizon=5, pt=50, sl=50, span=10)
    assert ev3 and all(e["label"] == 0 for e in ev3) and max(e["i0"] for e in ev3) <= 34
    tail = label(rows, horizon=10, pt=2, sl=2, span=20)
    assert max(e["i0"] for e in tail) <= len(rows) - 1 - 10        # no barrier-hit survivors in the tail
    ev4 = label(flat, horizon=5, pt=50, sl=50, span=10, sign_at_expiry=True)
    assert {e["label"] for e in ev4} <= {-1, 1}
    # uniqueness: non-overlapping labels 1.0; two identical spans 0.5 each
    evs = [{"i0": 0, "i1": 2}, {"i0": 3, "i1": 5}]
    add_uniqueness(evs, 6)
    assert [e["uniqueness"] for e in evs] == [1.0, 1.0]
    evs = [{"i0": 0, "i1": 2}, {"i0": 0, "i1": 2}]
    add_uniqueness(evs, 3)
    assert [e["uniqueness"] for e in evs] == [0.5, 0.5]
    print("triple_barrier self-test passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Triple-barrier labels with uniqueness weights")
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--horizon", type=int, default=20, help="Vertical barrier, in bars")
    ap.add_argument("--pt", type=float, default=2.0, help="Profit-take barrier, multiples of vol")
    ap.add_argument("--sl", type=float, default=2.0, help="Stop-loss barrier, multiples of vol")
    ap.add_argument("--span", type=int, default=50, help="EW span for the volatility estimate")
    ap.add_argument("--step", type=int, default=1, help="Start an event every N bars")
    ap.add_argument("--sign-at-expiry", action="store_true", help="Label vertical-barrier exits by return sign")
    ap.add_argument("--side", choices=["long", "short"], default="long", help="Trade side (a 'side' column overrides it)")
    ap.add_argument("--scale-horizon", action="store_true", help="Barriers = pt/sl x vol x sqrt(horizon)")
    ap.add_argument("--meta", action="store_true", help="Meta-labels: 1 = profit-take first, else 0")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        _self_test()
        return 0
    if not a.csv:
        ap.print_help()
        return 2
    if a.horizon < 1 or a.span < 2 or a.step < 1 or a.pt <= 0 or a.sl <= 0:
        print("error: horizon, step >= 1, span >= 2, pt and sl > 0", file=sys.stderr)
        return 2
    try:
        events = label(load(a.csv), a.horizon, a.pt, a.sl, a.span, a.step, a.sign_at_expiry,
                       side=1 if a.side == "long" else -1, scale_horizon=a.scale_horizon, meta=a.meta)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    w = csv.writer(sys.stdout)
    w.writerow(["t0", "t1", "side", "label", "ret", "vol", "uniqueness"])
    for e in events:
        w.writerow([e["t0"], e["t1"], e["side"], e["label"], f"{e['ret']:.6f}", f"{e['vol']:.6f}", f"{e['uniqueness']:.4f}"])
    counts = {k: sum(e["label"] == k for e in events) for k in sorted({e["label"] for e in events})}
    print(f"{len(events)} labels: {counts}; mean uniqueness "
          f"{sum(e['uniqueness'] for e in events) / max(1, len(events)):.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
