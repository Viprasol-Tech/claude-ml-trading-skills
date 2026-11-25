---
name: bet-sizing
description: Turn model probabilities into position sizes sensibly - calibrated probabilities first, size from the probability's edge over the break-even, Kelly and fractional Kelly with estimation error, discretised sizes to avoid churn, averaging active signals, caps by volatility, liquidity and risk limits, and costs. Use when converting a classifier's or meta-model's output into trades, when a model trades too often or too large, or when reviewing position-sizing code in an ML strategy.
---

# Bet sizing from model probabilities

A model that outputs 0.56 for "up" does not say how much to buy. Sizing is
a separate decision, and most of the risk lives there. Engineering guidance,
not advice; sources in `reference.md`.

## Steps

1. **Calibrate** the probabilities on out-of-fold data (purged), and check
   the reliability curve. Random-forest vote shares and margin-based scores
   are not probabilities; gradient boosting trained on log loss is often
   close to calibrated, but check it out of sample.
2. **Edge over break-even**: with payoff ratio b (average win / average
   loss), break-even probability is `1 / (1 + b)`. No edge, no trade.
3. **Size from the edge**:
   - **Kelly fraction** for a binary bet: `f* = p - (1 - p) / b`. It is the
     share of capital to **lose if the stop is hit**, not the position size:
     with a 2% stop, `f* = 0.1` means a position of 5x capital. Convert with
     `position = f* x capital / stop distance`, then apply leverage and risk
     caps. Full Kelly is far too aggressive when p and b are estimated: use a
     fraction (1/4 to 1/2 Kelly is common practice) and cap it.
   - A smooth heuristic mapping (AFML ch. 10: `z = (p - p0) / sqrt(p (1 - p))`,
     `size = 2 N(z) - 1`) gives sizes between -1 and 1 without Kelly's
     sensitivity. Centre it on the break-even probability `p0 = 1 / (1 + b)`
     rather than 0.5 when profit-take and stop differ; it is a scaling rule,
     not a statistical test.
4. **Average active bets**: when labels overlap, several signals are alive
   at once; size by the average of active signals, not the newest one.
5. **Discretise** sizes (for example steps of 0.1) and add a no-trade band,
   so tiny probability changes do not cause churn and costs.
6. **Cap**: volatility target per position, liquidity (a share of average
   volume), portfolio risk limits, and the hard limits of your order gate
   (claude-ai-trading-agent-skills).

## Pitfalls

- Sizing on in-sample probabilities (overconfident).
- Ignoring costs: an edge smaller than round-trip costs is a loss.
- Compounding full Kelly on an estimated edge: drawdowns far beyond what the
  backtest showed.
- Letting the model's size override risk limits.

## Checklist

- [ ] Probabilities calibrated on purged out-of-fold data.
- [ ] Break-even and costs included in the edge.
- [ ] Fractional Kelly or a bounded mapping; never full Kelly on estimates.
- [ ] Active-signal averaging, discretisation and a no-trade band.
- [ ] Volatility, liquidity and portfolio caps enforced in code.
