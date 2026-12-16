<div align="center">

<img src=".github/social-preview.png" alt="Claude ML Trading Skills: Claude Code skills for machine learning in trading without leakage or self-deception." width="100%">

# Claude Machine Learning Trading Skills: No Data Leakage

Claude Code skills for machine learning in trading, done right.

**Triple-barrier labels · purged cross-validation · leakage-free features · honest evaluation · bet sizing · research-to-live parity**<br>
Why your model scores 70% in cross-validation and loses money live, and how to stop it.

[![Stars](https://img.shields.io/github/stars/Viprasol-Tech/claude-ml-trading-skills?style=for-the-badge&logo=github&color=d9ae58)](https://github.com/Viprasol-Tech/claude-ml-trading-skills/stargazers)
[![License: MIT](https://img.shields.io/badge/license-MIT-25342f?style=for-the-badge)](LICENSE)
[![Claude Code](https://img.shields.io/badge/Claude_Code-skills_%2B_plugin-d97757?style=for-the-badge)](https://code.claude.com/docs/en/skills)
[![Skills](https://img.shields.io/badge/skills-6-765820?style=for-the-badge)](#-whats-inside)
[![CI](https://img.shields.io/github/actions/workflow/status/Viprasol-Tech/claude-ml-trading-skills/ci.yml?branch=main&style=for-the-badge&label=tests)](https://github.com/Viprasol-Tech/claude-ml-trading-skills/actions/workflows/ci.yml)

[Quick start](#-quick-start) · [What's inside](#-whats-inside) · [Examples](#-just-ask) · [Scripts](#-bundled-scripts) · [Questions](#-questions-people-ask) · [Changelog](CHANGELOG.md)

</div>

---

## 💬 Just ask

Install once, then talk to Claude Code normally. The right skill loads by itself.

```text
> Review this notebook: XGBoost on 5-day return signs, KFold(shuffle=True), 71% accuracy.
> Replace my labels with triple-barrier labels and add uniqueness weights.
> Set up purged k-fold with an embargo for my scikit-learn pipeline.
> Which of these features could be looking into the future?
> Turn my meta-model's probabilities into position sizes without full Kelly.
> Our live model drifts from the backtest. What should we monitor?
```

## 📦 What's inside

| Skill | What it does |
| --- | --- |
| 🏷️ **`labeling`** | **Triple-barrier** labels with volatility-scaled barriers and a time limit, meta-labeling, overlap and **uniqueness weights**, event sampling. Ships a **labeller**. |
| ✂️ **`purged-cv`** | Purged k-fold with **embargo**, walk-forward, CPCV, `TimeSeriesSplit(gap=)`, fitting everything inside the fold. Ships a **splitter** that counts leaks. |
| 🧪 **`features-no-leakage`** | The leaks hiding in library defaults: centred windows, full-sample scalers, revised data, release lags, adjusted prices; stationarity and fractional differencing; a leakage test. |
| 📊 **`model-evaluation`** | Metrics for trades not accuracy, calibration, baselines, MDI vs. MDA vs. SFI importance (and correlated-feature traps), deflated Sharpe, PBO, trial logs. |
| ⚖️ **`bet-sizing`** | Calibrated probabilities to sizes: break-even edge, fractional Kelly, active-signal averaging, discretisation, caps. |
| 🚀 **`ml-deployment`** | One feature library for research and live, parity tests, model registry, shadow and paper stages, drift monitoring, kill criteria. |

Methods follow López de Prado, *Advances in Financial Machine Learning*
(2018), and the papers and library docs linked from each skill's
`reference.md`. Engineering guidance only, not investment advice.

## ⚡ Quick start

**Option A: Claude Code plugin (recommended)**

```bash
claude plugin marketplace add Viprasol-Tech/claude-ml-trading-skills
claude plugin install ml-trading-lab@claude-ml-trading-skills
```

Skills are then available as `/ml-trading-lab:<skill>` and load
automatically when your request matches.

Want every Viprasol plugin? Add the [Viprasol marketplace](https://github.com/Viprasol-Tech/claude-plugins) once:
`claude plugin marketplace add Viprasol-Tech/claude-plugins`, then
`claude plugin install <plugin>@viprasol`.

**Option B: the open `skills` installer** ([skills.sh](https://skills.sh), needs Node.js)

```bash
npx skills add Viprasol-Tech/claude-ml-trading-skills --agent claude-code
```

Choose all skills when it asks: some of them share a script.

**Option C: installer** (copies the skills to `~/.claude/skills`)

```bash
git clone https://github.com/Viprasol-Tech/claude-ml-trading-skills
cd claude-ml-trading-skills
bash install.sh                                        # macOS / Linux
powershell -ExecutionPolicy Bypass -File install.ps1   # Windows
```

No API keys, no accounts, no network calls. The scripts need only Python 3.10+
(no numpy or pandas required).

## 🧰 Bundled scripts

**`triple_barrier.py`** - labels that match how a stop-and-target trade is paid:

```text
$ python triple_barrier.py prices.csv --horizon 20 --pt 2 --sl 2 --span 50 > labels.csv
1430 labels: {-1: 630, 0: 46, 1: 754}; mean uniqueness 0.145
```

Mean uniqueness 0.145: overlapping labels mean only about one in seven is new
information. Use the `uniqueness` column as sample weights.

**`purged_cv.py`** - folds that do not leak:

```text
$ python purged_cv.py labels.csv --folds 5 --embargo-pct 0.01 --compare
1430 samples, 5 folds (purged k-fold, embargo 15 samples)
fold 1: test 0-285 (286), train 1118, purged/embargoed 26, leaks 0  (plain KFold: 11 leaking)
fold 2: test 286-571 (286), train 1111, purged/embargoed 33, leaks 0  (plain KFold: 18 leaking)
fold 3: test 572-857 (286), train 1111, purged/embargoed 33, leaks 0  (plain KFold: 18 leaking)
```

With shuffled KFold on the same labels, 286 of 286 test samples share bars
with a training sample: the leak is everywhere, not just at fold edges.

## ❓ Questions people ask

### Why does KFold cross-validation give inflated scores on stock price data?

Shuffled KFold puts near-copies of test samples in training, so scores look far better than any live result. Financial samples are not independent: a label built from the next 20 bars overlaps the labels around it. Purge training samples whose `[t0, t1]` overlaps the test fold, then add an embargo, for example 1% of samples.
[More on this](plugins/ml-trading-lab/skills/purged-cv/SKILL.md)

### Does CalibratedClassifierCV still support cv="prefit" in scikit-learn?

As of November 2026, current scikit-learn no longer documents `cv="prefit"`. Instead, calibrate an already-fitted model wrapped in `FrozenEstimator` on a later, disjoint period. With an integer or default `cv`, CalibratedClassifierCV uses `StratifiedKFold`, so pass your purged splits for financial data.
[More on this](plugins/ml-trading-lab/skills/purged-cv/SKILL.md)

### Is mlfinlab still open source, and what replaces it for purged CV?

No. As of November 2026, mlfinlab from Hudson & Thames is commercial and closed-source, and older tutorials that `pip install mlfinlab` refer to the former open version. For purged cross-validation, `purgedcv` (MIT) offers `PurgedKFold` and `CombinatorialPurgedCV`, and `skfolio` has `CombinatorialPurgedCV` with `purged_size` and `embargo_size`.
[More on this](plugins/ml-trading-lab/skills/purged-cv/SKILL.md)

### How do I turn the Kelly fraction into a position size for a trading model?

The Kelly fraction is the share of capital to lose if the stop is hit, not the position size. With a 2% stop, `f* = 0.1` means a position of 5x capital. Convert with `position = f* x capital / stop distance`, then apply leverage and risk caps. Use a fraction such as 1/4 to 1/2 Kelly, which is common practice.
[More on this](plugins/ml-trading-lab/skills/bet-sizing/SKILL.md)

Answers come from the linked skills, checked in November and December 2026. Rules, fees and limits change, so confirm one before you rely on it.

## 🗂️ Repository layout

```text
.claude-plugin/marketplace.json          marketplace manifest
plugins/ml-trading-lab/
  .claude-plugin/plugin.json             plugin manifest
  skills/<skill>/SKILL.md                one folder per skill
  skills/<skill>/reference.md            sources
  skills/labeling/scripts/triple_barrier.py
  skills/purged-cv/scripts/purged_cv.py
tests/validate_repo.py                   CI: manifests, frontmatter, links, scripts
```

## ⚠️ Disclaimer

This project is for **educational and engineering purposes only** and is **not
financial or investment advice**. Machine learning models for trading fail
often and expensively; out-of-sample and paper results come before any real
money. Viprasol Tech is not affiliated with Wiley, scikit-learn or any author
or library mentioned here.

## 🤝 Contributing

Corrections that cite the paper, book chapter or library docs are the most
valuable contribution. See [CONTRIBUTING.md](CONTRIBUTING.md) and run
`python tests/validate_repo.py` before opening a PR. More free Claude Code
packs from Viprasol:
[claude-youtube-analytics-skills](https://github.com/Viprasol-Tech/claude-youtube-analytics-skills) ·
[claude-mt5-skills](https://github.com/Viprasol-Tech/claude-mt5-skills) ·
[claude-trading-risk-skills](https://github.com/Viprasol-Tech/claude-trading-risk-skills) ·
[claude-execution-tca-skills](https://github.com/Viprasol-Tech/claude-execution-tca-skills) ·
[claude-discord-bot-skills](https://github.com/Viprasol-Tech/claude-discord-bot-skills) ·
[claude-freqtrade-skills](https://github.com/Viprasol-Tech/claude-freqtrade-skills) ·
[claude-whatsapp-business-skills](https://github.com/Viprasol-Tech/claude-whatsapp-business-skills) ·
[claude-telegram-bot-skills](https://github.com/Viprasol-Tech/claude-telegram-bot-skills) ·
[claude-broker-api-skills](https://github.com/Viprasol-Tech/claude-broker-api-skills) ·
[claude-backtesting-skills](https://github.com/Viprasol-Tech/claude-backtesting-skills) ·
[claude-prediction-market-skills](https://github.com/Viprasol-Tech/claude-prediction-market-skills) ·
[claude-audio-editing-skills](https://github.com/Viprasol-Tech/claude-audio-editing-skills) ·
[claude-ai-trading-agent-skills](https://github.com/Viprasol-Tech/claude-ai-trading-agent-skills) ·
[claude-trading-skills](https://github.com/Viprasol-Tech/claude-trading-skills) ·
[claude-options-trading-skills](https://github.com/Viprasol-Tech/claude-options-trading-skills) ·
[claude-prop-firm-skills](https://github.com/Viprasol-Tech/claude-prop-firm-skills) ·
[claude-market-data-skills](https://github.com/Viprasol-Tech/claude-market-data-skills) ·
[claude-tradingview-automation-skills](https://github.com/Viprasol-Tech/claude-tradingview-automation-skills) ·
[claude-crypto-bot-skills](https://github.com/Viprasol-Tech/claude-crypto-bot-skills) ·
[claude-fintech-skills](https://github.com/Viprasol-Tech/claude-fintech-skills) ·
[claude-india-stack-skills](https://github.com/Viprasol-Tech/claude-india-stack-skills) ·
[claude-voice-agent-skills](https://github.com/Viprasol-Tech/claude-voice-agent-skills) ·
[claude-video-editing-skills](https://github.com/Viprasol-Tech/claude-video-editing-skills).

## 📬 Contact — Viprasol Tech Private Limited

Building ML trading research or a production model pipeline? We design and
build them, leakage checks included.

- 🌐 Website: [viprasol.com](https://viprasol.com)
- ✉️ Email: [support@viprasol.com](mailto:support@viprasol.com)
- 💬 Telegram: [t.me/viprasol_help](https://t.me/viprasol_help) · 📱 WhatsApp: +91 96336 52112
- 🐙 GitHub: [@Viprasol-Tech](https://github.com/Viprasol-Tech) · 💼 [LinkedIn](https://www.linkedin.com/in/viprasol/) · 𝕏 [@viprasol](https://twitter.com/viprasol)

## License

[MIT](LICENSE) © 2026 Viprasol Tech Private Limited
