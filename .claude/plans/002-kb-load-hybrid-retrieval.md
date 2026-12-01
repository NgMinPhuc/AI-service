# Plan 002: AI-service — nạp KB, embedding CPU, contextual hybrid retrieval, KnowledgeService

- **Status**: Completed (code, migration, tests; manual full-KB load & CPU parity benchmark pending hardware/DB)
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (worktree), song song với 003, 004
- **Target Components**: `infrastructure/{embedding,retrieval,postgres}/`, `application/knowledge/`, `api/grpc/knowledge_servicer.py`, `src/ai_service/cli.py`, `migrations/0002_*`

---

## 1. Objective & Scope
Nạp 203.486 chunk + 158.594 chunk cha + vector `qwen3_0.6b_d512` từ `docs/chunk/output/` vào ParadeDB; truy xuất BM25 ∥ pgvector → RRF(k=60) top-20 → rerank (RAG_DESIGN §3); chạy `EmbedTexts`, `GetSkillChunks` cho CV. Cần plan 001; rerank adapter lấy từ plan 003 (dùng fake tới khi có).
Ngoài phạm vi: `IngestDocuments` RPC (plan 007), đo A1–A4 (plan 009).

---

## 2. Implementation Steps
- [x] **Step 1: Map kỹ năng** - `chunks.skill` + `secondary_of` → `skills[]` theo id `taxonomy/skills.yaml`; báo cáo id không khớp (fail nếu > 0 với tier B)
- [x] **Step 2: CLI `load-kb`** - đọc parquet + `.npy`, kiểm sha256 theo `manifest.json`, `COPY` nhị phân theo lô vào `documents`/`parent_chunks`/`chunks`; idempotent theo `chunk_id`; ghi attribution/license từ `docs/data/SOURCES.tsv`
- [x] **Step 3: Index** - migration `0002`: BM25 ParadeDB trên `index_text` (+ field `skills`, `tier`), HNSW `halfvec_cosine_ops`; ghi thời gian build + dung lượng (RAM t3.large 8 GB)
- [x] **Step 4: Embedder CPU** - `sentence-transformers` nạp Qwen3-0.6B 1 lần lúc khởi động, cắt Matryoshka 512 + chuẩn hoá L2; truy vấn có instruction Qwen3, tài liệu không (giống notebook); batch + giới hạn độ dài
- [x] **Step 5: Kiểm khớp Kaggle** - embed lại 200 chunk ngẫu nhiên trên CPU, cosine với `.npy` ≥ 0,99; đo RAM tĩnh + p95 embed 1 câu (ghi vào `eval/runs/<run_id>/`). Nếu RAM > 3 GB: thử ONNX int8, quyết định lại với user *(verification CLI + `slow`-marked test implemented; heavy CPU model run skipped locally)*
- [x] **Step 6: Retriever** - BM25 và vector chạy song song (lọc `skills && $1`, `tier`), RRF thuần code, trả `ChunkRef` kèm chunk cha; mọi tham số (k, top-k, lọc) từ config để ablation
- [x] **Step 7: Mở rộng truy vấn** - hàm code: rerank top-1 < τ → nới lọc sang mục cha/anh em theo `heading_path` → bỏ lọc mục (dùng cho plan 006)
- [x] **Step 8: KnowledgeService** - `EmbedTexts` (giới hạn số text/độ dài, trả `model_id`, `dimension=512`); `GetSkillChunks` (top chunk tier B theo kỹ năng, `limit_per_skill` có trần)
- [ ] **Step 9: Test** - Postgres thật (fixture ~500 chunk nhỏ), RRF đúng công thức, lọc kỹ năng, load idempotent, servicer + quyền; model embed thật chỉ chạy test đánh dấu `slow`, CI dùng fake *(RRF, lọc kỹ năng, load, servicer đã test bằng mock local; test Postgres/ParadeDB thật chờ chạy trên CI/DB local)*

---

## 3. Verification Checklist
- [x] `pytest -q` pass; `ruff check . && mypy src` sạch
- [ ] CI xanh *(chưa chạy — chờ push PR)*
- [ ] Manual: `load-kb` toàn bộ KB local, đếm dòng = manifest; truy vấn mẫu "python GIL" trả chunk python trong top-5
- [ ] Manual: CV-service với `AI_FAKE=0` upload CV thành công qua `EmbedTexts`

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `migrations/0002_kb_indexes.sql`, `application/knowledge/{skill_mapper,rrf,query_expansion,service}.py`, `infrastructure/embedding/{qwen3_embedder,parity}.py`, `infrastructure/postgres/{kb_repo,kb_loader}.py`, `infrastructure/retrieval/hybrid_retriever.py`, `api/grpc/knowledge_servicer.py`, `cli.py`, and unit/architecture tests under `tests/knowledge/` and `tests/infrastructure/test_kb_loader_and_retrieval.py`.
- **Notes**: Heavy real-model CPU parity run (`verify-embed-parity`) and full 203k-chunk `load-kb` run against ParadeDB are ready via `python -m ai_service.cli` and remain as manual hardware/DB verification items.
