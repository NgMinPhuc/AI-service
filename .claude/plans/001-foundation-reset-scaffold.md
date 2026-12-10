# Plan 001: AI-service — dọn nền, scaffold theo khuôn CV-service, schema DB, auth, CI

- **Status**: Completed
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (tuần tự, chặn mọi plan sau)
- **Target Components**: `pyproject.toml`, `scripts/sync-proto.sh`, `proto/`, `taxonomy/`, `src/ai_service/{domain,application,infrastructure,api}`, `migrations/`, `Dockerfile`, `.github/workflows/ci.yml`, `CLAUDE.md`, `README.md`

---

## 1. Objective & Scope
Đưa repo về nền sạch khớp docs mới ([ai-service](../../../docs/ai-service/README.md), ADR-0002..0006): gRPC `:8103`, ParadeDB, proto chung từ `Interview-proto`. Server chạy được, mọi RPC trả `UNIMPLEMENTED` nhưng có auth.
Ngoài phạm vi: logic RAG, policy, model (plan 002–007).

---

## 2. Implementation Steps
- [x] **Step 1: Backup + nhánh** - tar `src/ tests/ eval/ requirements.txt pytest.ini ruff.toml` → `../.backup/2026-12-01-ai-service-skeleton.tar.gz`; nhánh `feat/foundation` từ `origin/main`; giữ `.claude/ .githooks/ .github/guardrails.yml`; `data/` (6,3 GB, legacy) chỉ gitignore, không xoá
- [x] **Step 2: Bỏ stack cũ** - xoá Qdrant/Celery/Redis/Neo4j/Groq/Cerebras/FastAPI; `pyproject.toml` theo CV-service + `langgraph`, `sentence-transformers` (torch CPU wheel), `numpy`, `scipy`, `pyarrow`; ruff + mypy strict
- [x] **Step 3: Proto + taxonomy** - `scripts/sync-proto.sh` copy `proto/` + `taxonomy/skills.yaml` từ Interview-proto, ghi `proto/shared/SOURCE` (SHA); sinh `src/gen` (ai, common, identity)
- [x] **Step 4: Domain** - model thuần stdlib: `Chunk`, `Card`, `Nugget`, `CardKind`, nhãn L1/L3, `GuardVerdict`, `TurnCost`; port `Embedder`, `Retriever`, `Reranker`, `LLMClient`, `VerifierClient`, `GuardClient`, `CardBank`, `KbRepository`, `JobRepository`, `TraceRepository`; lỗi domain
- [x] **Step 5: Migration `0001_initial.sql`** - `CREATE EXTENSION vector, pg_search`; bảng `documents`, `chunks` (`index_text`, `heading_path`, `parent_id`, `skills text[]`, `tier`, `split`, `license`, `attribution`, `embedding halfvec(512)`), `parent_chunks`, `cards`, `nuggets`, `build_jobs`, `build_job_items`, `turn_traces` (id, hash, token, $, ms; **không** lưu text user), `llm_usage`; index BM25 + HNSW cosine tạo ở plan 002 sau khi nạp
- [x] **Step 6: Config** - pydantic-settings: `GRPC_PORT`, `DATABASE_URL`, `IDENTITY_GRPC_ADDR`, `JWT_EXPECTED_*`, model ID (L1/L2/L3/rerank), `EMBED_MODEL_PATH`, `EMBED_DIM=512`, τ/τ_off/θ/k, trần $ ngày, cờ `*_FAKE` (bị từ chối khi `APP_ENV≠dev`, như Interview)
- [x] **Step 7: Auth interceptor** - port `CV-service/.../auth.py` (JWKS qua Identity `GetJwks`): `AdminService` cần `ADMIN`; `SessionService` chỉ `SERVICE` (Interview); `KnowledgeService` `SERVICE` hoặc JWT user chuyển tiếp từ CV
- [x] **Step 8: Server** - grpc.aio, health, reflection (chỉ dev), 3 servicer stub, OTel interceptor + log JSON không chứa text user; `main.py` composition root chọn adapter thật/giả
- [x] **Step 9: Docker + CI** - Dockerfile non-root (model embedding mount volume, không nhét vào image); CI: proto SOURCE, ruff, mypy, pytest với service `paradedb/paradedb:0.27.1-pg17`, build + push GHCR `ai-service:dev`
- [x] **Step 10: Docs repo** - viết lại `CLAUDE.md`, `README.md` (bỏ ADR-0009..0011, Qdrant, Cohere Embed); test kiến trúc layer giữ lại

---

## 3. Verification Checklist
- [x] `pytest -q` pass (layer test, auth, config từ chối fake ở prod; migration test skipped locally without `TEST_DATABASE_URL`, runs on ParadeDB in CI)
- [x] `ruff check . && mypy src` sạch
- [ ] Manual: `grpcurl` health OK; RPC không token → `UNAUTHENTICATED`, token CANDIDATE gọi Admin → `PERMISSION_DENIED` (covered by automated e2e tests in `tests/test_auth_and_grpc.py`; manual `grpcurl` + CI PR check pending push)

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: Branch `feat/foundation`, backup tar `../.backup/2026-12-01-ai-service-skeleton.tar.gz`, `pyproject.toml`, `scripts/sync-proto.sh`, `proto/shared/` + `taxonomy/skills.yaml` + `src/gen/`, `src/ai_service/{domain,application,infrastructure,api,main.py}`, `migrations/0001_initial.sql`, `Dockerfile`, `.github/workflows/ci.yml`, `CLAUDE.md`, `README.md`, `tests/` (46 passed, 1 skipped).
- **Notes**: `test_migrations.py` skips when `TEST_DATABASE_URL` is unset (runs against `paradedb/paradedb:0.27.1-pg17` in CI). Manual `grpcurl` smoke test and CI run on PR → `dev` remain for after push.
