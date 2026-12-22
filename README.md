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
| `CLAUDE_FAST_MODEL_ID` / `CARD_DRAFT_MODEL_ID` / `L3_MODEL_ID` | Bedrock models L1/L4/L5, L2, L3 (defaults: Haiku 4.5 `global.`, `deepseek.v3.2`, `openai.gpt-oss-120b-1:0`) |
| `RERANK_PROVIDER` / `RERANK_MODEL_PATH` | `local` (bge-reranker-v2-m3, required in Sydney) or `bedrock` (default) |
| `RERANK_MAX_LENGTH` / `RERANK_DTYPE` | Local reranker max tokens (`64`-`512`, default `256`) and dtype (`auto`\|`float32`\|`bfloat16`, default `auto`) |
| `BEDROCK_GUARDRAIL_ID` / `BEDROCK_GUARDRAIL_VERSION` | AWS Bedrock Guardrails for G1 input guard |
| `EMBED_MODEL_PATH` | Local path or HF repo for `Qwen3-Embedding-0.6B` |
| `EMBED_FAKE` / `LLM_FAKE` / `VERIFIER_FAKE` / `RERANK_FAKE` / `GUARD_FAKE` | Set `true` for offline local dev |
