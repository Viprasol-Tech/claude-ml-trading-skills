# Security policy

## Reporting a vulnerability

Please report security problems privately through
[GitHub security advisories](https://github.com/Viprasol-Tech/claude-ml-trading-skills/security/advisories/new)
or by email to [support@viprasol.com](mailto:support@viprasol.com). Do not open a public issue.
We aim to reply within 3 working days.

## Scope

- The bundled scripts (`triple_barrier.py`, `purged_cv.py`) read local CSV files
  and make no network calls. A label that uses future data, or a split that
  leaks, is in scope.
- Skill instructions that could lead an assistant to produce leaking or overfit research:
  shuffled cross-validation on time series, full-sample preprocessing,
  or sizing from uncalibrated probabilities.

## Keep secrets out of chats

These skills never need your keys or funds. Never paste broker or exchange API keys,
broker API keys, model API keys or tokens into an issue, pull request or
chat. Use synthetic data and sandbox keys. If a key has been
exposed, rotate it with your provider immediately.
