---
name: features-no-leakage
description: Engineer trading features that are known at decision time and stable enough to learn from - point-in-time data and release lags (fundamentals, macro revisions), rolling windows that end at t not t+1, centred filters and full-sample normalisation as hidden lookahead, scaler and PCA fitting inside the training fold, stationarity (returns vs. prices, fractional differencing to keep memory), cross-sectional ranks, corporate-action adjusted inputs, timestamp alignment across sources, and a leakage test that shuffles the future. Use when building or reviewing features for an ML trading model, or when a model's backtest collapses live.
---

# Features without leakage

A feature is valid only if its value at time t could have been computed at
time t with data that existed then. Most leaks are not obvious bugs; they
are convenient library defaults. Sources in `reference.md`.

## Common leaks

| Leak | Example | Fix |
|---|---|---|
| Window includes the bar being predicted | `rolling(20).mean()` then predicting the same bar's close | lag features by one bar (`shift(1)`) relative to the label start |
| Centred filters and smoothers | `rolling(..., center=True)`, Savitzky-Golay, two-sided HP filter, `filtfilt` | causal (one-sided) filters only |
| Full-sample normalisation | `StandardScaler().fit(X)` before splitting; z-scores with the full-sample mean | fit inside each training fold; or rolling/expanding statistics |
| Revised data | GDP, earnings as later revised; index members as of today | point-in-time (as-first-reported) data and membership by date |
| Release lag | quarterly results dated to the quarter end | date by the announcement time (plus a lag) |
| Adjusted prices | dividend-adjusted series built with future dividends | raw prices plus actions, or adjustment as of each date |
| Timestamp misalignment | daily bar from one vendor, news timestamped in another zone | align in UTC with the publication time (claude-market-data-skills) |
| Target leakage | a feature computed from the same future window as the label | build features from `[.., t0]` and labels from `(t0, t1]` only |
| Survivorship | universe = today's constituents | point-in-time universe |

## Stationarity

- Prices are not stationary; most models need inputs whose distribution is
  stable: returns, ratios, z-scores against rolling windows, ranks.
- Returns throw away memory (level information). **Fractional
  differencing** with order d between 0 and 1 keeps as much memory as
  possible while passing a stationarity test; choose the smallest d that
  passes, using the fixed-width window method so each value uses a finite,
  past-only window.
- Cross-sectional features (rank of momentum across the universe on each
  date) are often more stable than time-series levels.

## A leakage test worth running

1. Train and evaluate your pipeline normally.
2. Re-run it with the label column shifted forward or replaced by future
   returns from a different period, or with features computed from data
   shuffled in time.
3. If scores barely drop, or if a "random" feature gets high importance,
   something in the pipeline sees the future.

Also: drop one feature at a time and look for any single feature that is
too good (an accuracy jump from 52% to 70% usually means leakage, not
genius).

## Checklist

- [ ] Every feature computed from data timestamped at or before `t0`.
- [ ] Release and revision lags applied for fundamentals and macro data.
- [ ] No centred or two-sided filters; no full-sample statistics.
- [ ] Preprocessing fitted inside each training fold.
- [ ] Stationarity checked; fractional differencing where memory matters.
- [ ] Leakage test run and documented.
