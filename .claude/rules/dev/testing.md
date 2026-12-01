# Testing Rules (any framework)

## What to test
- Every behavior change ships with tests. **Every bug fix ships with a regression test** that fails before the fix.
- Test behavior through public interfaces, not private internals. Refactors shouldn't break tests.
- Cover: happy path, boundaries (empty, zero, max, unicode, very long), invalid input, error paths from dependencies, and authorization.
- Pyramid: many fast unit tests, fewer integration tests, few E2E tests for critical user journeys.

## Test design
- Arrange-Act-Assert, one behavior per test. The name states scenario + expectation: `rejects_expired_code`, `returns_404_when_order_missing`.
- Use table-driven/parameterized tests for input permutations.
- Expected values come from the spec, not from copying the code's current output.
- Assertions are specific: check the value, error type or code, not just "no error" or "not null".

## Test doubles
- Mock only at architectural boundaries (repositories, gateways, clock, queues). Never mock the unit under test or value objects.
- Prefer fakes (in-memory implementations) over deep mock chains. Verify interactions only when the interaction *is* the behavior.
- Use real dependencies for integration tests: containers or emulators (e.g. Testcontainers), not shared dev databases.

## Determinism (no flaky tests)
- **Never use sleep to wait for async work.** Wait on a condition (channel, latch, event, polling with a timeout).
- Control time, randomness and IDs: inject a fake clock, a seeded RNG, a deterministic ID generator.
- No real network or external services in unit tests. No dependence on test order, locale, timezone or the machine clock.
- Each test creates and cleans up its own data. Tests must pass in parallel and in any order.
- A flaky test is a bug: fix it or quarantine it with a ticket. Never just re-run until green.

## Concurrency
- Run the race/thread-safety detector where the platform has one (e.g. `-race`, ThreadSanitizer) for concurrent code.
- Test cancellation, timeouts and duplicate delivery for workers and consumers.

## Test data
- Use builders or factories with valid defaults, overriding only what the test cares about.
- Obviously fake data only: `user@example.com`, never real customer data, PII or production dumps.

## Hygiene
- Tests are production code: readable, no duplication of complex setup (use helpers), no commented-out tests.
- Keep the suite fast. Unit tests should run in seconds. Tag slow tests separately.
- Coverage is a signal, not a goal. Aim for high coverage of changed lines, not 100% overall.
