# Observability Rules (logs, metrics, traces, any vendor)

Goal: from an alert, jump to the trace, then to the logs of that exact request.

## Correlation
- Every request or job gets a trace/correlation ID at the edge (accept the W3C `traceparent` header, or generate one) and propagates it to every downstream call, queue message and log line.
- Pass the request context (deadline, trace, user/tenant ID) through every function call on the request path. Never start a fresh context mid-request.

## Logging
- Structured logs (JSON or key-value) only. No string-concatenated messages.
- Constant message plus fields: `msg="payment failed" order_id=… error=…`, not `"payment for order 123 failed"`.
- Every log line in a request includes `trace_id` (and `span_id` if tracing is enabled), `service` and `env`.
- Levels:
  - `ERROR`: needs a human, actionable
  - `WARN`: degraded but handled
  - `INFO`: business events and lifecycle
  - `DEBUG`: off in production by default
- Log an error **once**, where it's handled, not at every layer it passes through.
- Never log secrets, tokens, passwords, full request bodies or PII. Mask or omit them.

## Metrics
- Services: **RED** per endpoint or operation (Rate, Errors, Duration histogram). Resources: **USE** (Utilization, Saturation, Errors) for pools, queues and workers.
- Naming: `<namespace>_<subsystem>_<name>_<unit>`, base units (`_seconds`, `_bytes`, `_total` for counters).
- **Cardinality rule**: labels must have bounded values. Never use user IDs, order IDs, emails, raw URLs, timestamps or error messages as labels. Use route templates (`/orders/{id}`).
- Attach trace exemplars to latency histograms where supported.

## Tracing
- Span names: `<component>.<operation>`, e.g. `http.GET /orders/{id}`, `db.orders.select`, `payment.charge`.
- Use semantic-convention attributes (`http.*`, `db.*`, `messaging.*`) plus a few domain IDs (`order.id`). No payloads or secrets.
- Record errors on the span and set the error status. Always end spans, including on error paths.

## Health & alerts
- Expose liveness (the process is alive) and readiness (dependencies are OK) separately.
- Alert on symptoms users feel (error rate, latency SLO burn, queue age), not on every cause. Every alert links a runbook.
- New metrics, spans and alerts are documented in the observability guide, in the same PR.
