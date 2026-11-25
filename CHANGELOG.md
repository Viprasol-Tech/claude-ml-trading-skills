# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-11-25

### Added
- `ml-trading-lab` Claude Code plugin with 6 skills: `labeling`, `purged-cv`,
  `features-no-leakage`, `model-evaluation`, `bet-sizing`, `ml-deployment`.
- `triple_barrier.py`: volatility-scaled triple-barrier labels with t0/t1
  spans and average-uniqueness weights.
- `purged_cv.py`: purged k-fold with embargo and walk-forward splits, with a
  leak counter and a comparison against plain KFold.
