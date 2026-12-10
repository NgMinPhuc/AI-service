<!-- Title: <type>(<scope>): <subject> [TICKET-KEY]   — see .claude/skills/git-pr/SKILL.md -->

## Why
<!-- Problem and ticket link. -->

## What changed
- <!-- one bullet per behavior change -->

## How to test
<!-- Commands or steps, plus the expected result. -->

## Risk & rollback
<!-- Blast radius, feature flag, how to revert, data implications. -->

## Screenshots / logs
<!-- UI or ops changes only. Mask secrets and PII. -->

## Pre-PR checklist
- [ ] Rebased on the latest default branch; no conflicts
- [ ] Format, lint, type-check, build and tests pass locally (output checked, not assumed)
- [ ] Self-reviewed the full diff
- [ ] New behavior has tests; every bug fix has a regression test
- [ ] No debug code, commented-out code, or untracked TODOs
- [ ] No secrets or PII in code, tests, fixtures, logs or screenshots
- [ ] Docs, API docs, changelog and config examples updated
- [ ] Migrations are backward compatible and reversible
- [ ] Diff ≤400 changed lines (excluding generated files), or split into stacked PRs
- [ ] Every commit has `Signed-off-by` and `Refs:` (CI checks this)
