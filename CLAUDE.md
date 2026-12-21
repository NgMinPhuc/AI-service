# AI-service

Stateless interview engine, hybrid KB retrieval (ParadeDB BM25 + pgvector `halfvec(512)`), corrective-RAG card bank, and self-hosted embeddings (Qwen3-Embedding-0.6B).

## Architecture (Clean Architecture, 4 layers)

Dependency direction: `api -> application -> domain <- infrastructure`. `main.py` is the composition root. Enforced by `tests/architecture/test_layers.py`.

- `src/ai_service/domain/`: Pure stdlib models, enums, domain errors, and `Protocol` ports (`Embedder`, `Retriever`, `Reranker`, `LLMClient`, `VerifierClient`, `GuardClient`, `CardBank`, `KbRepository`, `JobRepository`, `TraceRepository`).
- `src/ai_service/application/`: Use cases, LangGraph workflows, deterministic interview policy.
- `src/ai_service/infrastructure/`: `config.py` (pydantic-settings), `auth.py` (RS256 JWKS via Identity `GetJwks`), `logging.py` (JSON, no user text), `telemetry.py` (OTel), `postgres/` (ParadeDB + migrations), Bedrock (LLM/Guardrails) and embedding adapters.
- `src/ai_service/api/grpc/`: `SessionService`, `KnowledgeService`, `AdminService` servicers and gRPC aio server builder.
- `src/gen/`: Generated Python/gRPC stubs from `proto/shared/` (synced from `Interview-proto`).

## Auth & RBAC

- `ai.AdminService/*`: requires `ADMIN` role (only AI-service API exposed via Traefik).
- `ai.SessionService/*`: requires `SERVICE` role (called only by `Interview-service`).
- `ai.KnowledgeService/*`: accepts `SERVICE` or forwarded user JWT from `CV-service`.
- `grpc.health.v1.Health/*` and `grpc.reflection.*` (dev only): public.

## Key Invariants

- **Stateless**: never persist `SessionState` in AI-service; `turn_traces` stores only IDs, SHA-256 hash, tokens, cost, and latency — never user text.
- **No fakes outside dev**: `*_FAKE=true` flags are rejected at startup when `APP_ENV != dev`.
- **Self-hosted embeddings**: model files are mounted at `/models` (never baked into Docker image).
- **Proto sync**: run `./scripts/sync-proto.sh <sha>` and `buf generate proto/shared` to update `proto/shared/` and `src/gen/`.
- **Docs**: `../docs/01-docs/2-services/ai.md`, `../docs/01-docs/3-ai/LLM_CALLS.md`, `../docs/01-docs/3-ai/POLICY.md`.

## Commands

```bash
pytest -q
ruff check .
mypy src
```
