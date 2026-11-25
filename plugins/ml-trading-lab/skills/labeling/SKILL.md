---
name: labeling
description: Build machine-learning labels for trading that match how a strategy actually trades - triple-barrier labels with volatility-scaled profit-take and stop barriers and a time limit, why fixed-horizon return signs are a poor target, meta-labeling (a model that decides whether to act on a primary signal and how much), overlapping labels and average uniqueness as sample weights, class imbalance, and event sampling (CUSUM). Includes a tested triple-barrier labeller that outputs t0/t1 spans for purged cross-validation. Use when creating targets for a trading classifier, reviewing an ML trading notebook, or when a model scores well offline but trades badly.
allowed-tools: Bash(python ${CLAUDE_SKILL_DIR}/scripts/triple_barrier.py *)
---

# Labels for trading models

Most ML trading projects fail at the target, not the model. "Will the close
in 5 days be higher?" ignores volatility, stops and path, and creates labels
that overlap in time. Methods from López de Prado, *Advances in Financial
Machine Learning* (2018); sources in `reference.md`.

## Tool

```bash
python ${CLAUDE_SKILL_DIR}/scripts/triple_barrier.py prices.csv --horizon 20 --pt 2 --sl 2 --span 50 > labels.csv
python ${CLAUDE_SKILL_DIR}/scripts/triple_barrier.py prices.csv --horizon 20 --pt 1.5 --sl 1 --step 5 --sign-at-expiry > labels.csv
```

`prices.csv`: `time,close[,high,low][,side]`. Output per event: `t0, t1`
(label start and end), `side`, `label` (+1 profit-take first, -1 stop first,
0 or the return sign at the time limit; 1/0 with `--meta`), `ret` (the
trade's return at the barrier, or at the close for time-limit exits), `vol`
and `uniqueness`. Volatility at `t0` uses only returns up to `t0`. With
high/low, a bar that touches both barriers is labelled -1 (stop assumed
first). All events whose time limit runs past the data are dropped, so the
tail is not biased towards barrier hits. `--side short`, or a `side` column
with a primary model's signals (-1, 0, 1), labels short trades and meta-labels.

## Triple-barrier labels

1. **Barriers scale with volatility**: profit-take at `+pt x vol`, stop at
   `-sl x vol`, so a 2% move means something different in a quiet and a
   volatile regime.
2. **A time limit** (vertical barrier) matches how positions are closed.
3. **The label is the first barrier touched**, which is how a stop and
   target strategy is actually paid.

Choose `pt`, `sl` and the horizon to match the strategy you will trade, not
to maximise accuracy: labels tuned on the test set are overfitting. Note that
`vol` is a one-bar volatility: barriers of `2 x vol` over a 20-bar horizon are
hit within a few bars and the time limit rarely binds. Use `--scale-horizon`
(barriers scaled by `vol x sqrt(horizon)`) when the time limit should matter.

## Meta-labeling

Keep a simple primary model (a rule, a crossover, a discretionary signal)
for the side, and train a second model to predict whether each primary
signal hits its profit target before its stop. The meta-model's probability
then decides whether to trade and how much (`bet-sizing`). Benefits: higher
precision, a model that answers a narrower question, and an interpretable
primary signal.

## Overlap and sample weights

Labels that span 20 bars and start every bar share up to 19 bars of
information. Treating them as independent overstates the data and leaks
across folds. Use:

- **average uniqueness** (output column) as sample weights, or to
  sub-sample (sequential bootstrap) in bagging;
- **t0/t1 spans** in purged cross-validation (`purged-cv`);
- fewer, more distinct events (`--step`, or CUSUM-filter events on large
  moves) when uniqueness is very low (mean uniqueness 0.15 means about one
  in seven labels is new information).

## Checklist

- [ ] Target matches the trade (barriers, horizon, side).
- [ ] Volatility and every input known at `t0`.
- [ ] Label end `t1` stored and used for purging.
- [ ] Sample weights or event spacing account for overlap.
- [ ] Class balance checked; zero-labels handled on purpose.
- [ ] Barrier parameters fixed before looking at test results.
