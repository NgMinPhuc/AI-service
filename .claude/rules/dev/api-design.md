---
paths:
  - "**/*.{proto,graphql,gql}"
  - "**/{openapi,swagger,asyncapi}*"
  - "**/api/**"
  - "**/{controllers,handlers,routes,resolvers,endpoints}/**"
  - "**/*{handler,controller,route,router,resolver,endpoint}*"
  - "**/*{Handler,Controller,Route,Router,Resolver,Endpoint,Resource}*"
---
# API Design Rules (REST / RPC / GraphQL / events)

## Contract first
- Design and review the contract (OpenAPI, proto, SDL, AsyncAPI) **before** implementing. The contract file is the source of truth.
- Follow the existing API's conventions over generic best practice: casing, naming, envelope, pagination style.

## Resources & naming (REST)
- Plural nouns, lowercase kebab-case paths, no verbs: `GET /orders/{id}`, `POST /orders/{id}/cancellations`.
- Methods mean what they say: GET is safe; PUT and DELETE are idempotent; POST creates or triggers.
- Consistent field casing across the whole API. ISO-8601 UTC timestamps (`2026-11-23T10:00:00Z`). Money as `{amount: "12.34", currency: "EUR"}` or integer minor units.
- IDs are opaque strings. Never expose auto-increment IDs where enumeration is a risk.

## Status codes & errors
- 200/201/204 for success; 400 validation; 401 unauthenticated; 403 forbidden; 404 not found; 409 conflict; 422 business rule; 429 rate-limited; 5xx server errors only.
- One error format everywhere (see `dev/error-handling.md`), with stable machine-readable `code`s.

## Collections
- Always paginate lists. Prefer cursor-based (`?cursor=&limit=`) for large or live data. Enforce a max `limit`.
- Filtering and sorting through documented, allow-listed params. Never pass raw query fragments through.

## Safety & reliability
- Unsafe operations that clients may retry (payments, orders) accept an **`Idempotency-Key`** header.
- Use optimistic concurrency for updates (`ETag`/`If-Match` or a `version` field) to prevent lost updates.
- Validate every input (type, length, range, format). Reject unknown fields if the API is strict.
- Authorize every request at the object level (does *this* caller own *this* resource?).
- Rate-limit public and auth endpoints. Return `Retry-After`.

## Compatibility & versioning
- **Additive changes only** within a version: new optional fields, new endpoints. Clients must ignore unknown fields.
- Breaking changes (removing or renaming fields, changing types or meaning, new required input) need a new version plus a deprecation period, with a `Deprecation`/`Sunset` header and a changelog entry.
- Never reuse a removed field name or protobuf field number. Reserve them.

## Events & webhooks
- Event names are past-tense facts with a schema version. Payloads include `id`, `type`, `occurredAt` and `version`.
- Consumers must be idempotent (dedupe by event ID). Webhooks are signed (HMAC) and retried with backoff.

## Documentation
- Every endpoint has an example request and response for success and for each error case. Update `docs/api` in the same PR.
