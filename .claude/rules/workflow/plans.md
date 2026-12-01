# Planning Rules (`.claude/plans/`)

Consistent with the global `~/.claude/rules/plan.md`. This file adds project detail and never relaxes it.

## When a plan is required
- **Required**: every feature, bugfix, refactor, test suite, migration, config/infra change, or architecture change. This includes changes to `.claude/` (rules, agents, hooks, settings).
- **Not required**: answering questions, explaining code, read-only investigation. Edits to a plan file itself are also exempt.
- If a "quick fix" grows past ~3 files or ~30 lines, stop and write a plan.

## File
- Path: `.claude/plans/<NNN>-<kebab-case-task>.md`. `NNN` is the next zero-padded number after the highest existing one. Never reuse or renumber.
- **≤50 lines** (aim; never above 60). Compact, imperative, actionable.

## Sharing plans (the user's choice)
- Kit setup git-ignores `.claude/plans/` by default, so plans start as personal notes. To share them, the user deletes that `.gitignore` line (or adds `!.claude/plans/`) and commits.
- The AI never changes that choice: no edits to that `.gitignore` entry, no `git add -f` of plans.
- When plans are ignored, PR descriptions and handoffs **summarize** the plan instead of linking a file that won't exist for reviewers.

## Template
```markdown
# Plan NNN: <Task title>
- **Status**: Pending Approval | In Progress | Completed | Abandoned
- **Date**: YYYY-MM-DD | **Subagents**: <names or none>
- **Target Components**: <files/modules>
---
## 1. Objective & Scope
<1-2 sentences: goal, what is in scope, what is explicitly out of scope>
---
## 2. Implementation Steps
- [ ] **Step 1: <verb + object>** - `path/...` (agent: <name>)
---
## 3. Verification Checklist
- [ ] Tests pass: `<command>`
- [ ] Lint / type-check clean: `<command>`
- [ ] Manual check: <what and how>
---
## 4. Completion Summary
- **Completed**: YYYY-MM-DD | **Deliverables**: <key files>
- **Notes**: <outcome, deviations, follow-ups>
```

## Lifecycle
1. **Draft** with `Pending Approval`. Show the user a short summary, including the key decisions and trade-offs they need to judge.
2. **Approval gate**: no implementation edits until the user explicitly approves. Silence is not approval.
3. **In Progress**: tick each checkbox as soon as that step is done, not at the end.
4. **Scope change**: if the user adds scope, update the plan first. If the approach must change materially, re-ask for approval.
5. **Completed**: all boxes ticked, verification commands run with real output, summary filled in. Do not mark done any step you skipped; write it in Notes instead.
6. **Abandoned**: set the Status and give the reason in Notes. Never delete plans; they are the project's decision history.

## Good steps
- Each step can be verified on its own (it builds and its tests pass) and is ≤ ~1 hour of human work.
- Name the files and the agent tier (`build-*-lite` / standard / `-pro`) for each step.
- Put risky or irreversible steps (migrations, deletes, deploys) in their own step, with a rollback note.
