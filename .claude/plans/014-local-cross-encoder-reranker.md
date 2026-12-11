# Plan 014: Reranker tự host (bge-reranker-v2-m3) để chạy ở Sydney

- **Status**: In Progress
- **Date**: 2026-12-11 | **Owner**: blake | **Subagents / skills**: Claude (main) -> Orca worker gemini-4-neon-low (code) -> Claude review
- **Refs**: root plan 046 (dựng đủ thẻ), ADR-0004, plan 044 (Tokyo Amazon Rerank), ABLATION A2/A6
- **Target**: `src/ai_service/infrastructure/rerank/`, `infrastructure/config.py`, `main.py`, `cli.py`, `scripts/download_model.sh`, `Dockerfile`

## 1. Context
Tài khoản AWS mới bị SCP khoá trong `ap-southeast-2`; Sydney không có model rerank nào trên Bedrock (đã liệt kê).
Workflow dựng thẻ cần rerank (`card_build/nodes.py:202`, mở rộng truy vấn khi < τ). Hiện chỉ có
`CohereReranker` (Bedrock, `infrastructure/bedrock/reranker.py`) và `FakeReranker`.

## 2. Scope
- **In**: adapter `LocalCrossEncoderReranker` (bge-reranker-v2-m3, CPU); config `RERANK_PROVIDER=bedrock|local|fake`
  (giữ `RERANK_FAKE` tương thích); tải model vào volume; test; ADR-0007 (root docs).
- **Out**: quét lại τ/τ_off trên dev set (làm sau khi có thẻ pilot, plan riêng); ablation local vs Amazon.
- **Impact**: image AI (+thời gian tải model lần đầu), RAM container `ai` 3g -> 4g, docs ADR.

## 3. Design Decisions
- bge-reranker-v2-m3: đa ngôn ngữ, CrossEncoder có sẵn trong sentence-transformers, điểm sigmoid 0–1 như Amazon. Bỏ Qwen3-Reranker (cần bản convert, chậm hơn trên CPU).
- Chạy trong process AI, `asyncio.to_thread`, batch 16, max_length 512. Bỏ: service rerank riêng (thêm 1 container).
- Model nạp lazy 1 lần, đường dẫn `RERANK_MODEL_PATH=/models/bge-reranker-v2-m3` (volume như embedding).

## 4. Implementation Steps
- [x] **Step 1: Adapter** - `infrastructure/rerank/local_cross_encoder.py`, implement `domain.ports.Reranker` - worker - done khi trả `top_n` chunk có `score` 0–1, giảm dần.
- [x] **Step 2: Config + wiring** - `config.py` (`RERANK_PROVIDER`, `RERANK_MODEL_PATH`), `main.py:153`, `cli.py:240` - worker - done khi chọn đúng adapter theo env.
- [x] **Step 3: Tải model** - `scripts/download_model.sh` thêm bge-reranker-v2-m3 - worker - done khi script tải được vào thư mục chỉ định.
- [x] **Step 4: Tests** - `tests/infrastructure/test_local_reranker.py`: thứ tự đúng với model giả (mock CrossEncoder), top_n, chunks rỗng; wiring theo env - worker.
- [ ] **Step 5: Docs** - root `docs/adr/ADR-0007-local-reranker.md` (≤30 dòng), cập nhật CLAUDE.md root mục Bedrock - Claude.
- [ ] **Step 6: PR -> dev, CI xanh thì merge** - Claude.

## 5. Risks & Mitigations
- CPU chậm (online thêm vài giây/lượt) -> top-k vào rerank 20, đo latency; nếu > 3 s thì giảm còn 10.
- τ của Amazon không áp được -> giữ τ hiện tại cho pilot, ghi rõ chưa hiệu chỉnh; quét lại ở plan sau.
- RAM -> mem_limit ai 4g, đo `docker stats` lúc dựng thẻ.

## 6. Verification Checklist
- [ ] `pytest` + `ruff check` + `mypy` sạch cho phần chạm vào.
- [ ] Manual: chạy adapter thật trên 1 truy vấn + 20 chunk KB, top-1 hợp lý, ghi latency.

## 7. Completion Summary
- **Completed**: — | **Deliverables**: — | **Notes**: —
