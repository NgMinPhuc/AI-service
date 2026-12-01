# Error Handling Rules (any language)

## Never lose an error
- Never swallow errors: no empty `catch`, no ignored return errors, no `catch (e) { log; continue }` without a deliberate reason in a comment.
- Handle an error **or** propagate it, not both (don't log and rethrow at every layer; that duplicates logs).
- Add context when propagating: what operation and which IDs, e.g. `"load invoice inv_123: <cause>"`. Keep the original cause chained or wrapped.

## Classify errors
| Kind | Example | Handling |
|---|---|---|
| Validation / client | bad input, not found, conflict | Return a typed error → 4xx-style response, no stack trace to the client |
| Business rule | insufficient balance, expired code | Typed domain error with a stable code |
| Transient | timeout, connection reset, 503, deadlock | Retry with backoff + jitter, idempotent ops only |
| Programmer / invariant | nil/null deref, impossible state | Fail loudly, alert, fix the bug. Never retry. |

- Define domain errors as named types or sentinel values with stable **codes** (`DISCOUNT_EXPIRED`). Never match on message strings.
- Map errors to transport codes **once**, at the delivery boundary.

## Error responses
- Use one consistent format across the API: `{ "error": { "code", "message", "details", "traceId" } }` or the project's equivalent (e.g. RFC 9457 problem details).
- The message is human-readable and safe. Never expose stack traces, SQL, internal hostnames, file paths or secrets.
- Include a correlation/trace ID so support can find the logs.

## Crashes and panics
- No panics, process exits or unhandled exceptions in library or business code. Return errors.
- Recover or catch-all only at boundaries (request middleware, worker loop, main) to log, report and return 500. Never to continue silently.
- On startup, fail fast and clearly on invalid config or missing dependencies.

## Retries & timeouts
- Every network or I/O call has a timeout. No infinite waits.
- Retries: bounded attempts (e.g. 3), exponential backoff with jitter, only for transient errors and idempotent operations. Respect `Retry-After`.
- Propagate cancellation (request deadline/context/abort signal) to every downstream call.

## Resources
- Always release resources on every path (files, connections, locks, transactions): use `finally`, `defer`, `using`, `with` or try-with-resources.
- Roll back transactions on any error before returning.
