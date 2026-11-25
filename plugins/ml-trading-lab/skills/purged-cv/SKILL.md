---
name: purged-cv
description: Cross-validate trading models without leakage - why shuffled KFold and even plain time-series splits leak when labels span time, purging training samples that overlap the test window, an embargo after the test fold, walk-forward (expanding or rolling) validation, combinatorial purged CV (CPCV) for many backtest paths, scikit-learn's TimeSeriesSplit gap parameter, and nested tuning. Includes a tested purged k-fold / walk-forward splitter that reports leaking samples. Use when evaluating or tuning any ML model on financial time series, reviewing a notebook that uses KFold or train_test_split(shuffle=True) on prices, or when cross-validation scores look too good.
allowed-tools: Bash(python ${CLAUDE_SKILL_DIR}/scripts/purged_cv.py *)
---

# Purged cross-validation

Financial samples are not independent: a label built from the next 20 bars
overlaps the labels around it, and features are serially correlated.
Shuffled KFold puts near-copies of test samples in training, so scores look
far better than any live result. Methods from López de Prado (2018); sources
in `reference.md`.

## Tool

```bash
python ${CLAUDE_SKILL_DIR}/scripts/purged_cv.py labels.csv --folds 5 --embargo-pct 0.01 --compare
python ${CLAUDE_SKILL_DIR}/scripts/purged_cv.py labels.csv --folds 5 --walk-forward
```

Input: `t0,t1` per sample sorted by `t0` (the `labeling` tool's output).
It prints each fold's test range, training size, how many samples were
purged or embargoed, and the number of training samples that still overlap
the test span (must be 0). Lists, numpy arrays and pandas Series are
accepted (used by position); NaN or infinite times are rejected. `--compare` shows how many samples plain
contiguous KFold would leak. In Python:

```python
from purged_cv import purged_kfold
for train_idx, test_idx in purged_kfold(t0, t1, k=5, embargo_pct=0.01):
    model.fit(X[train_idx], y[train_idx], sample_weight=w[train_idx])
```

## The rules

| Method | Use |
|---|---|
| Shuffled `KFold`, `train_test_split(shuffle=True)` | never on time series |
| Contiguous KFold without purging | still leaks at fold edges when labels span time |
| **Purged KFold + embargo** | model selection when the relationship is assumed stable |
| **Walk-forward** (train on the past only) | closest to live; use for the final estimate |
| **CPCV** (combinatorial purged) | many out-of-sample paths to see the spread of results; for the probability of backtest overfitting use CSCV (`model-evaluation`) |
| `TimeSeriesSplit(gap=...)` (scikit-learn) | walk-forward with a fixed gap; set `gap` at least the label horizon |

- **Purge**: drop training samples whose `[t0, t1]` overlaps the test fold's
  span.
- **Embargo**: also drop the training samples that start right after the
  purge zone (for example 1% of samples), because serial correlation leaks
  backwards. The embargo comes on top of purging (AFML snippet 7.2).
- **Fit everything inside the fold**: scalers, feature selection, PCA,
  target encoding, hyperparameters (nested CV). Fitting a scaler on all data
  before splitting is leakage too (`features-no-leakage`).
- **Probability calibration** needs its own purged split:
  `CalibratedClassifierCV` with an integer or default `cv` uses
  `StratifiedKFold`; pass your purged splits (an iterable of train/test
  indices), or calibrate an already-fitted model wrapped in `FrozenEstimator`
  on a later, disjoint period (current scikit-learn no longer documents
  `cv="prefit"`).

## Libraries

- **purgedcv** (MIT): `PurgedKFold`, `WalkForwardSplit`,
  `CombinatorialPurgedCV`, `CombinatoriallySymmetricCV` with the scikit-learn
  splitter protocol (version 1.0 released November 2026: pin it).
- **skfolio**: `CombinatorialPurgedCV` with `purged_size` and `embargo_size`.
- **mlfinlab** (Hudson & Thames) is now commercial and closed-source; older
  tutorials that `pip install mlfinlab` refer to the former open version.
- The bundled `purged_cv.py` has no dependencies and is easy to audit.

## Reading the results

- Report the spread across folds or CPCV paths, not just the mean.
- Compare with a dumb baseline (always long, previous-sign, random with the
  same trade count) under the same splits.
- If walk-forward is much worse than purged k-fold, the relationship is not
  stable: trust walk-forward.
- Count every model, feature set and hyperparameter you tried; deflate the
  final Sharpe (`model-evaluation`).
