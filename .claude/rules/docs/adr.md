---
paths:
  - "**/adr/**"
  - "**/decisions/**"
---
# Architecture Decision Record (ADR) Rules

Write an ADR for any decision that is costly to reverse:
- adopting or replacing a framework, database, queue or cloud service
- changing module or service boundaries, API style, auth model, or data ownership
- picking a cross-cutting pattern (e.g. event sourcing, outbox, multi-tenancy)

## Hard limits
- **≤50 lines per ADR**, including the template. One decision per ADR. If it doesn't fit, the decision is too big: split it.
- Location and name: `docs/adr/ADR-<NNNN>-<kebab-title>.md` (4-digit, sequential, never reused).

## Template
```markdown
# ADR-NNNN: <Decision as a short statement>
- **Status**: Proposed | Accepted | Deprecated | Superseded by ADR-XXXX
- **Date**: YYYY-MM-DD | **Deciders**: <names/roles> | **Ticket**: <KEY>

## Context
<Problem, constraints, forces. Facts and numbers, 3-8 lines.>

## Decision
<What we will do, in active voice: "We will ...". 2-6 lines.>

## Alternatives considered
- <Option>: <why rejected, 1 line each, 2-4 options>

## Consequences
- Positive: ...
- Negative / trade-offs: ...
- Follow-ups: <tickets, migrations, monitoring>
```

## Rules
- Context states the problem without assuming the answer. Include measurable drivers: load, latency, cost, team size.
- Always list at least one real alternative, including "do nothing" when relevant.
- Consequences must include negatives. An ADR with no downsides is not credible.
- Accepted ADRs are **immutable**. To change a decision, write a new ADR and set the old one to `Superseded by ADR-XXXX`. Only the Status line of an old ADR may be edited.
- Link the ADR from the code or docs it governs, and from the PR that implements it.
- The AI drafts with Status `Proposed`. Only the user marks it `Accepted`.
