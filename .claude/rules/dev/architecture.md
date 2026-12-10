# Architecture Rules (any stack)

## Layers and dependency direction
```
Delivery (HTTP / RPC / CLI / UI / consumers) → Application (use cases) → Domain ← Infrastructure (DB, cache, queue, APIs)
```
- **Domain**: entities, value objects, business rules, and interfaces for what it needs (repositories, gateways). No framework, DB driver, HTTP or SDK imports.
- **Application/use cases**: orchestrate domain objects and transactions. Depend only on domain interfaces.
- **Infrastructure**: implements domain interfaces. All SQL, network calls and vendor SDKs live here.
- **Delivery**: maps transport ↔ use-case DTOs, handles auth context and status codes. No business logic.
- Dependencies point **inward only**. Inner layers never import outer layers.

## Boundaries
- Organize by feature/domain module first, then by layer inside it (`orders/`, `billing/`), not one global `controllers/` folder.
- Modules talk through public interfaces or events, **never** through each other's internals or tables.
- Each module owns its data. Other modules reference it by ID, never by sharing tables or ORM models.
- Define interfaces where they are **consumed**, keep them small (1-5 methods), and name them by role (`OrderRepository`, `PaymentGateway`).

## Data flow
- Transport types (request/response JSON, protobuf, form models) never leak into the domain. Map at the boundary.
- Persistence types (ORM entities, rows) never leak out of infrastructure. Map to domain types.
- DTOs are flat and explicit. Never pass a whole domain entity to the client by default; it leaks fields.

## Side effects & integration
- External calls (HTTP, queues, email, payment) go behind an interface with: a timeout, a retry policy for idempotent operations only, and a circuit breaker if the call is critical.
- Never call an external service inside a DB transaction. Use the outbox pattern when a DB write and a message must both happen.
- Events are facts in the past tense (`OrderPaid`), versioned, and safe to process twice (idempotent consumers).

## Configuration & wiring
- Wire dependencies in one composition root (main/bootstrap). No service locators scattered around.
- Config comes from the environment and is validated at startup (see `.claude/rules/dev/config-release.md`). Fail fast on missing config.

## Evolving the architecture
- Start as a modular monolith. Split out a service only with a concrete driver (scaling, team ownership, isolation) recorded in an ADR.
- Cross-cutting changes (auth, error format, logging) get an ADR and are applied consistently across modules.
