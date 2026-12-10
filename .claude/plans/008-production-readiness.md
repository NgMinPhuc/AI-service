# Plan 008: AI-service — sẵn sàng production trên 1 EC2 t3.large (image, dữ liệu KB, RAM, smoke)

- **Status**: In Progress (code & scripts complete; manual EC2/compose-full/live-model verification pending)
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (sau 005 + 007)
- **Target Components**: `Dockerfile`, `scripts/{export_kb,restore_kb,download_model}.sh`, `scripts/smoke_e2e.py`, `src/ai_service/main.py`, `src/ai_service/api/grpc/server.py`, `README.md`; PR phụ ở `Interview-proto/deploy/compose.yaml`

---

## 1. Objective & Scope
AI chạy trong `docker compose --profile full` cùng 3 service khác trên EC2 CPU 8 GB (NFR8, NFR10), Interview và CV tắt `*_FAKE`. Cần 005 + 007 (+ pilot 006 để có thẻ thật).
Ngoài phạm vi: dựng EC2, lịch bật/tắt 8h–17h (plan workspace riêng ở root), adapter gRPC của client.

---

## 2. Implementation Steps
- [x] **Step 1: Model embedding** - script tải Qwen3-0.6B về volume `ai-models` (pin revision HF), mount read-only; healthcheck chỉ `SERVING` sau khi nạp model + DB sẵn sàng (`scripts/download_model.sh`, `src/ai_service/main.py`, `src/ai_service/api/grpc/server.py`, `Dockerfile`)
- [x] **Step 2: Dữ liệu KB prod** - `scripts/export_kb.sh` (`pg_dump -Fc` + sha256) và `scripts/restore_kb.sh` (verify sha256 + `pg_restore`); không build index trên EC2
- [ ] **Step 3: Ngân sách RAM** - chạy compose full local với `mem_limit` giả lập 8 GB: đo RAM từng container (AI, ParadeDB `shared_buffers`, Identity JVM, …); chỉnh `mem_limit` + tham số Postgres; nếu vượt → ONNX int8 hoặc bỏ granite/1024 chiều khỏi DB *(manual: requires Docker Compose full stack + real model)*
- [ ] **Step 4: Compose** - PR Interview-proto: env AI đủ (model ID, τ, trần $, `EMBED_MODEL_PATH`, JWT issuer/audience), volume model, `mem_limit`, healthcheck; Interview/CV `AI_FAKE=0` *(separate PR in `Interview-proto/deploy/compose.yaml`)*
- [x] **Step 5: Bảo mật** - container non-root (`appuser` 10001), không reflection ở prod (`enable_reflection=cfg.is_dev`), fake flags bị từ chối ngoài `dev`, JSON log redact user text/PII
- [x] **Step 6: Smoke e2e** - `scripts/smoke_e2e.py` (healthcheck → InitSession → 5 lượt correct/partial/wrong/injection/recovery → BuildReport, lưu kết quả vào `eval/runs/<run_id>/smoke_report.json`) *(script implemented; live run with real model pending)*
- [ ] **Step 7: Đo NFR** - p95 lượt (NFR3), $/lượt, RAM đỉnh; ghi vào run, không chép số vào docs *(manual: requires live run)*
- [x] **Step 8: Release** - runbook ngắn trong `README.md` (download model, export/restore KB, startup & smoke, rollback image); CI/GHCR tag chạy khi push PR

---

## 3. Verification Checklist
- [ ] CI xanh, image trên GHCR *(pending push/PR)*
- [ ] Manual: smoke e2e pass trên máy local giới hạn 8 GB
- [ ] Manual: rollback về image trước chạy lại được

---

## 4. Completion Summary
- **Completed**: 2026-12-01 (code & runbook deliverables) | **Deliverables**:
  - Composition root wired in `src/ai_service/main.py` & `src/ai_service/api/grpc/server.py` (all real/fake adapters for `KnowledgeService`, `SessionService`, `AdminService`, plus DB + `Qwen3CpuEmbedder.load()` readiness gate before `SERVING`).
  - `scripts/download_model.sh`, `scripts/export_kb.sh`, `scripts/restore_kb.sh`, `scripts/smoke_e2e.py`.
  - `Dockerfile` gRPC healthcheck (`grpc_health.v1`), `pyproject.toml` custom pytest markers (`slow`, `live`), and `README.md` production runbook.
- **Notes**:
  - Separate `Interview-proto/deploy/compose.yaml` PR needed to add to `ai` service: `APP_ENV=prod`, `JWT_EXPECTED_ISSUER`, `JWT_EXPECTED_AUDIENCE`, `L1_MODEL_ID`, `L2_MODEL_ID`, `L3_MODEL_ID`, `RERANK_MODEL_ID`, `POLICY_TAU`, `POLICY_TAU_OFF`, `POLICY_THETA`, `LLM_DAILY_BUDGET_USD`, `EMBED_MODEL_PATH=/models/Qwen3-Embedding-0.6B`, read-only volume `ai_models:/models:ro`, `mem_limit`, and gRPC `healthcheck`; plus `AI_FAKE=0` on `interview` and `cv` services.
  - Manual items remaining: local 8 GB compose-full RAM measurement, live smoke e2e with real Bedrock/Jev/Qwen3 models, GHCR image build & rollback verification.
