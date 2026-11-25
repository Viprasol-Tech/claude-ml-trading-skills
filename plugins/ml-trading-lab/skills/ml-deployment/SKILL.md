---
name: ml-deployment
description: Take an ML trading model from notebook to live safely - one feature pipeline shared by research and production (training/serving skew), point-in-time feature store, retraining schedule with walk-forward discipline, model registry and versioning, shadow mode and paper trading, monitoring of feature drift, prediction drift, calibration and live vs. backtest P&L, kill criteria decided in advance, and reproducibility. Use when deploying or reviewing a production ML trading system, or when live results differ from the backtest.
---

# Deploying ML trading models

Live results that differ from the backtest usually come from the pipeline,
not the market: different feature code, data arriving later than assumed,
or a retrain that quietly changed the model. Sources in `reference.md`.

## Parity first

- **One feature library** imported by research and production. Never
  re-implement features for live.
- **Same data timing**: live features use data as it arrives (with its
  delays); backtests must use the same availability times.
- **Parity test**: replay yesterday's live inputs through the research
  pipeline and compare predictions; they must match to rounding.

## Lifecycle

1. **Register** each model: code commit, data snapshot, label definition,
   features, hyperparameters, CV results, deflated Sharpe, trial count.
2. **Shadow mode**: predictions logged next to the live system, no orders,
   for a fixed period.
3. **Paper / small size** with the same execution code.
4. **Promote** only on pre-written criteria (out-of-sample period, no parity
   breaks, costs measured, drawdown within plan).
5. **Retrain** on a schedule in walk-forward fashion (train on data up to
   the retrain date only), and treat each retrain as a new model that goes
   through the same checks.

## Monitoring

| Signal | Alert when |
|---|---|
| Feature drift: population stability index or the KS **statistic** (not its p-value, which is tiny on large, autocorrelated samples) against training | the statistic exceeds a threshold set from historical rolling windows |
| Feature range | a key feature leaves its training range (separate, simple check) |
| Prediction drift | the share of long/short signals or average probability shifts |
| Calibration | realised hit rate in probability buckets diverges |
| Live vs. backtest P&L on the same period | tracking error beyond what costs explain |
| Data freshness and missing values | late or missing inputs (decide: no trade) |

## Kill criteria (decide before going live)

- Drawdown beyond a multiple of the backtest's worst (for example 1.5x).
- Live Sharpe or hit rate outside the backtest's confidence interval after
  N trades.
- Parity or data-freshness failures.

When a criterion triggers, stop trading the model, then investigate; do not
"wait for it to come back".

## Checklist

- [ ] Shared feature code; parity test passing.
- [ ] Model registry with full lineage.
- [ ] Shadow and paper stages completed.
- [ ] Drift, calibration and P&L monitoring with owners.
- [ ] Kill criteria written down and automated where possible.
