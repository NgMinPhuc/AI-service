# AI-service

Python 3.11 gRPC microservice (`:8103`) for stateless interview orchestration (`ai.SessionService`), offline KB/card-bank ingestion (`ai.AdminService`), and embeddings/skill chunks (`ai.KnowledgeService`).

Docs: [ai-service](../docs/01-docs/2-services/ai.md) · [ADR-0002](../docs/01-docs/4-adr/ADR-0002-four-microservices.md) · [LLM_CALLS.md](../docs/01-docs/3-ai/LLM_CALLS.md) · [POLICY.md](../docs/01-docs/3-ai/POLICY.md)

## Run & Test

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
./scripts/sync-proto.sh && buf generate proto/shared
cp .env.example .env && python -m ai_service.main
ruff check . && mypy src && pytest -q   # set TEST_DATABASE_URL for DB tests
```

## Key Environment Variables

Defaults work for local dev; see `src/ai_service/infrastructure/config.py` for the full list.

| Variable | Notes |
|---|---|
| `APP_ENV` | Required (`dev`, `staging`, `prod`); `*_FAKE` flags allowed only in `dev` |
| `DATABASE_URL` | ParadeDB DSN (migrations run automatically on startup) |
| `IDENTITY_GRPC_ADDR` | Identity-service address for `GetJwks` (default `localhost:8101`) |
| `AWS_REGION` | `ap-southeast-2` (Sydney; `au.`/`apac.`/`global.` profiles only) |
| `CLAUDE_FAST_MODEL_ID` / `L3_MODEL_ID` / `RERANK_MODEL_ID` | Bedrock model IDs (defaults: `global.anthropic.claude-haiku-4-5-20251001-v1:0`, `apac.amazon.nova-pro-v1:0`, `amazon.rerank-v1:0`) |
| `BEDROCK_GUARDRAIL_ID` / `BEDROCK_GUARDRAIL_VERSION` | AWS Bedrock Guardrails for G1 input guard |
| `EMBED_MODEL_PATH` | Local path or HF repo for `Qwen3-Embedding-0.6B` |
| `EMBED_FAKE` / `LLM_FAKE` / `VERIFIER_FAKE` / `RERANK_FAKE` / `GUARD_FAKE` | Set `true` for offline local dev |
