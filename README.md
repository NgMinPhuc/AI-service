# AI-service

Python 3.11 gRPC microservice (`:8103`) providing:
- **Offline KB & Card Bank (`ai.AdminService`)**: document ingestion into ParadeDB (`pg_search` BM25 + `pgvector` `halfvec(512)`), corrective-RAG card bank generation (Bedrock L2/L3), card listing and soft-delete.
- **Online Interview Engine (`ai.SessionService`)**: stateless `InitSession`, `ConductTurn` (G1 input guard + hybrid retrieval + L1 grading + deterministic policy), and `BuildReport`.
- **Knowledge & Embeddings (`ai.KnowledgeService`)**: `GetSkillChunks` and `EmbedTexts` (self-hosted Qwen3-Embedding-0.6B) for `CV-service`.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

# Sync shared protos & taxonomy from Interview-proto
./scripts/sync-proto.sh
buf generate proto/shared

# Run checks
ruff check .
mypy src
pytest -q
```

## Running the Server

```bash
cp .env.example .env
python -m ai_service.main
```

## Database (ParadeDB)

Migrations live in `migrations/` and run automatically on startup against `DATABASE_URL` (`paradedb/paradedb:0.27.1-pg17`).
Set `TEST_DATABASE_URL` to run Postgres/ParadeDB integration tests locally.

## Production Runbook (Single EC2)

### 1. Download embedding model (once per host)
```bash
./scripts/download_model.sh /var/lib/ai-models/Qwen3-Embedding-0.6B
```
Mount `/var/lib/ai-models` read-only at `/models` in Docker Compose. The gRPC healthcheck reports `SERVING` only after PostgreSQL readiness (`SELECT 1`) and `Qwen3-Embedding-0.6B` model loading complete.

### 2. Export & Restore KB (no index build on EC2)
```bash
# Local machine (after ingestion + card-bank build):
DATABASE_URL=postgresql://ai_app:pw@localhost:5432/ai ./scripts/export_kb.sh ./backups

# Copy dump + .sha256 to EC2, then restore:
DATABASE_URL=postgresql://ai_app:pw@paradedb:5432/ai ./scripts/restore_kb.sh ./backups/ai_kb_<ts>.dump
```

### 3. Startup & Smoke E2E
```bash
docker compose -f deploy/compose.yaml --profile full up -d
python3 scripts/smoke_e2e.py --ai-addr localhost:8103 --service-token "$SERVICE_JWT"
```
Smoke metrics (p95 latency, estimated cost, guard verdicts) are written to `eval/runs/<run_id>/smoke_report.json`.

### 4. Rollback Image
```bash
# Set AI_IMAGE to the previous immutable SHA tag in .env, then recreate:
AI_IMAGE=ghcr.io/ngminphuc/ai-service:<prev-sha> docker compose -f deploy/compose.yaml --profile full up -d ai
```
