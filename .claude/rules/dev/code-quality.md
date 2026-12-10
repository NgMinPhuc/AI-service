# Code Quality Rules (any language)

## Consistency first
- Match the conventions already in the codebase (naming, layout, error style, test style), even over a "better" style. Find the closest existing example and follow it.
- Use the project's formatter and linter. Never hand-format or fight them. Never reformat untouched code.

## Naming
- Names say **what**, not how: `activeUsers`, not `list2` or `tmpData`. Booleans read as questions: `isExpired`, `hasAccess`.
- Functions are verbs (`calculateTotal`); types are nouns (`Invoice`). Avoid noise words: `Manager`, `Helper`, `Util`, `Data`, `Info`.
- Units go in names when not typed: `timeoutMs`, `sizeBytes`, `priceCents`.
- Same concept, same word everywhere. Don't mix `customer`, `client` and `user` for one thing.

## Functions & modules
- One responsibility per function. Aim for ≤40 lines and ≤4 parameters (use an options object/struct beyond that).
- Early returns over nested `if`s. Max nesting depth: 3.
- Pure functions where possible. Isolate side effects (I/O, time, randomness) at the edges so the logic is testable.
- No hidden global mutable state. Pass dependencies in explicitly (dependency injection).
- Inject time, randomness and IDs (clock, RNG, ID generator) so tests can control them.

## Simplicity
- YAGNI: no speculative abstractions, plugin systems or configuration for a single use case. Rule of three: abstract on the third duplication, not the first.
- Prefer boring, explicit code over clever code. Optimize only with a measurement (see `dev/concurrency-performance.md`).
- Delete dead code, unused flags and commented-out code. Version control remembers.

## Comments
- Comment **why** (intent, constraints, trade-offs, links to tickets/ADRs), never **what** the code already says.
- Public APIs get doc comments: purpose, parameters, return value, errors, and an example if non-obvious.
- `TODO`/`FIXME` must carry a ticket: `TODO(SHOP-210): ...`. Untracked TODOs are not allowed.

## Types & data
- Make invalid states unrepresentable: enums/union types over free strings, value objects over raw primitives for IDs, money, emails.
- Never use floating point for money. Use integer minor units or a decimal type.
- Store and compute times in UTC. Convert to local time only for display. Always carry timezone/offset info.
- Validate at the boundary once, then trust typed values inside.

## Magic values
- No magic numbers or strings. Use named constants or config, with units.
