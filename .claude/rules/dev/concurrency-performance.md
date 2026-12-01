# Concurrency & Performance Rules (any runtime)

## Concurrency
- Every background task (thread, goroutine, coroutine, worker, timer) has an **owner and a stop path**: it honors cancellation and exits on shutdown. No fire-and-forget.
- Graceful shutdown: stop accepting work, drain in-flight work with a deadline, then close resources in reverse order of creation.
- Protect shared mutable state: prefer immutability or message passing, then locks or atomics. Hold locks briefly and never across I/O.
- Acquire multiple locks in one global order (prevents deadlock). Never call unknown callbacks while holding a lock.
- Bound everything: worker pools, queues, buffers, fan-out and retries. An unbounded queue is a memory leak waiting for traffic.
- Make consumers and handlers **idempotent**. Assume at-least-once delivery and duplicate requests.
- Use the platform's race or thread-sanitizer in tests for concurrent code.

## Performance: measure first
- No optimization without a measurement: profile, benchmark, query plan, or flame graph. State the before and after numbers in the PR.
- Optimize the algorithm and the I/O pattern before micro-tuning. Look at the big-O and the number of round-trips per request.
- Set budgets for hot paths (e.g. p95 latency, allocations, bundle size), and check them in CI where feasible.

## Common wins (check these first)
- N+1 queries and calls inside loops → batch or join.
- Missing indexes / full scans → index for the real query pattern.
- Unbounded result sets → paginate, stream, or set limits.
- Repeated expensive work → cache with an explicit TTL, a size bound and an invalidation strategy. Never use an unbounded in-memory cache.
- Sequential independent I/O → run concurrently, with a concurrency limit.
- Large payloads → compress, project only the needed fields, paginate.

## Caching rules
- Every cache entry has an owner, a key scheme (include version and tenant), a TTL, and a documented staleness tolerance.
- Prevent stampedes: request coalescing or a lock on miss, plus jittered TTLs.
- Never cache per-user or authorized data under a shared key.

## Resource hygiene
- Reuse clients and connection pools. Don't create a new client per request.
- Stream large files instead of loading them into memory. Close every stream, response body and handle.
- Set timeouts on every outbound call and server-side request handling.
