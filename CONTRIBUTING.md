# Contributing

Thanks for helping people build trading models that survive contact with live markets. Fixes, new skills, better
checklists and corrections are all welcome.

## Ways to help

- **Fix a fact.** Libraries change and methods get refined; cite the paper, book chapter or docs page. If a rule, limit
  or header is out of date, open a PR with a link to the official source.
- **Improve a skill.** Each skill is a folder in `plugins/ml-trading-lab/skills/`
  with a `SKILL.md` (YAML frontmatter `name` + `description`, then instructions).
- **Add a skill.** Same layout. Keep `SKILL.md` under 500 lines; put long
  reference material in a separate file linked from it.
- **Improve the scripts** in `labeling/scripts` and `purged-cv/scripts`.
  They must stay standard-library only and keep their `--self-test` passing.

## Before you open a PR

```bash
python tests/validate_repo.py
python plugins/ml-trading-lab/skills/labeling/scripts/triple_barrier.py --self-test
python plugins/ml-trading-lab/skills/purged-cv/scripts/purged_cv.py --self-test
```

Code samples must run as written and use sandbox or paper accounts only; never
real API keys, access tokens, webhook secrets or client IDs.

## Ground rules

- Accuracy over volume: cite official docs for platform facts.
- Regulatory content is engineering guidance, not legal or tax advice; cite the paper, book chapter or library docs.
- Never include real API keys, account numbers or personal data.
