---
paths:
  - "**/*.md"
  - "**/*.mdx"
  - "docs/**"
---
# Documentation Writing Rules

Applies to READMEs, guides, runbooks, API docs and design notes. ADRs follow `docs/adr.md`. Plans follow `workflow/plans.md`. Agent, rule and skill definitions are exempt from the length limits.

## Start from the reader
Before writing, state (to yourself) three things:
1. **Who reads it**: new dev, on-call engineer, API consumer, PM, auditor.
2. **What they must be able to do afterwards**: run X, debug Y, decide Z.
3. **What they already know**: skip what they know, define what they don't.

Write only what serves that goal. Cut history, opinions and implementation details the reader doesn't need.

## Length limits (hard)
| Type | Max lines | Examples |
|---|---|---|
| Short doc | **60** | How-to, runbook entry, component README, API endpoint page |
| Long doc | **100** | Architecture overview, onboarding guide, design doc |

- Over the limit: split into linked pages (index + detail pages), never squeeze lines.
- Count every line, including code blocks and blank lines. Tables and lists beat prose.

## Structure
- First 3 lines: what this is, who it's for, and the one thing to do next.
- Order by the reader's task: **Prerequisites → Steps → Expected result → Troubleshooting**.
- One idea per section, with headings the reader would scan for. Keep paragraphs to 3 sentences.
- Every command and example must be copy-pasteable and verified against the current code. Show the expected output.
- Include the failure path: common errors and what to do about them.

## Style
- Active voice, second person ("Run…", "You will see…"). Plain words. Define every acronym once.
- Absolute dates (`2026-11-23`) and explicit versions, never "recently" or "the new API".
- Placeholders in `<angle-brackets>`. Never real secrets, hostnames, customer data or personal emails.
- Link instead of duplicating. Each fact lives in exactly one place.

## Maintenance
- Docs change in the **same PR** as the behavior they describe.
- Add `Last verified: <date>` to runbooks and setup guides. Delete docs that are wrong and nobody will fix: wrong docs are worse than none.
