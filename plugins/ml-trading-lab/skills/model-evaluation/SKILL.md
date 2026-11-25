---
name: model-evaluation
description: Evaluate ML trading models by what they earn, not by accuracy - precision, recall and F1 for the trades taken, probability calibration, P&L and Sharpe of a backtest built from out-of-fold predictions with costs, baselines, feature importance (MDI vs. MDA/permutation vs. single-feature) computed with purged CV and its traps with correlated features, multiple-testing corrections (deflated Sharpe ratio, probability of backtest overfitting, t-statistic hurdle near 3), and how to report results. Use when comparing trading models, reading an ML trading paper or notebook, or deciding whether a model is good enough to paper trade.
---

# Evaluating ML trading models

A 55% accurate classifier can lose money (small wins, large losses), and a
45% accurate one can make money. Evaluate the trading decision. Sources in
`reference.md`.

## Metrics that matter

| Metric | Why |
|---|---|
| Precision of the trades taken, by side | how often an acted-on signal pays |
| Average win vs. average loss, expectancy per trade after costs | accuracy alone hides payoff asymmetry |
| P&L, Sharpe, max drawdown of a backtest from **out-of-fold** predictions | the money view, with costs and realistic fills |
| Calibration (reliability curve, Brier score) | probabilities drive bet sizing; miscalibrated probabilities size badly |
| Log loss | penalises confident mistakes |
| Turnover and cost per trade | many marginal signals die after costs |

Always compare with baselines under the same splits and costs: buy and
hold, the primary signal without the model (for meta-labeling), and a model
on shuffled labels.

## Feature importance

| Method | Notes |
|---|---|
| MDI (impurity, tree models) | in-sample, biased towards high-cardinality features; fast but only a hint |
| MDA / permutation importance | out-of-sample drop in score when a feature is shuffled; compute with **purged** folds |
| SFI (single feature importance) | one model per feature; immune to substitution, misses interactions |

With correlated features, permutation importance spreads or hides
importance (shuffling one feature while its twin remains). Cluster
correlated features and permute clusters, or use SFI alongside. A
"random noise" feature added on purpose shows the noise floor.

## Multiple testing

Every model, feature set, label definition and hyperparameter tried is a
trial. The best of many trials looks good by luck.

- **Deflated Sharpe Ratio**: probability that the true Sharpe is above zero
  after accounting for the number of trials and non-normal returns
  (`backtest-auditor` in claude-trading-skills computes it).
- **Probability of Backtest Overfitting (PBO)** via combinatorially
  symmetric cross-validation: how often the in-sample winner ranks below the
  median out of sample.
- Research on factor discovery argues for t-statistics around 3 rather than
  2 when many factors have been tried.

Keep a trial log from day one (model, features, labels, parameters,
out-of-fold score); without it, no honest deflation is possible.

## Reporting

State the label definition, splits (purge, embargo, walk-forward), number
of trials, costs and slippage, out-of-fold metrics with their spread, the
baselines, and the deflated Sharpe. A single equity curve is not evidence.
