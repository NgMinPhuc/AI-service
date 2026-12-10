# Plan 005: AI-service — SessionService: InitSession, ConductTurn (guard → chấm có truy xuất), BuildReport

- **Status**: Completed (code & automated tests; manual real-model benchmarks pending)
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (sau khi 002, 003, 004 merge)
- **Target Components**: `application/session/{conduct_turn,lead_in,grade_context,service}.py`, `api/grpc/session_servicer.py`, `infrastructure/postgres/trace_repo.py`, `tests/`

---

## 1. Objective & Scope
Ghép online ③ theo [RAG_DESIGN §5](../../../docs/ai/RAG_DESIGN.md): mỗi lượt 1 embed + 1 rerank + 1 Jev G1 + 1 Claude L1; AI stateless. Chạy được với thẻ fixture trước khi plan 006 có thẻ thật. Mục tiêu p95 ≤ 5 s (NFR3), deadline Interview 15 s.
Ngoài phạm vi: dựng thẻ (006), đo A10/A11/A14/A16 (009).

---

## 2. Implementation Steps
- [x] **Step 1: Câu dẫn** - cosine embedding thẻ ↔ `profile.cv_passages[].embedding` (đã có sẵn từ CV); chọn đoạn cao nhất ≥ ngưỡng, ghép template "In your project X you used Y…"; dưới ngưỡng thì không câu dẫn; ghi `cv_passage_id`
- [x] **Step 2: InitSession** - policy init (004) → thẻ đầu + câu dẫn + `first_question_sources`; trả `out_of_kb_skills`
- [x] **Step 3: Chặn code** - độ dài token min/max → `TOO_SHORT`/`TOO_LONG` (không gọi model nào)
- [x] **Step 4: Truy xuất 1 lần** - embed câu trả lời; hybrid lọc kỹ năng top-20; **1 lời gọi rerank** trên (chunk của thẻ ∪ top-20): max điểm phần chunk thẻ < τ_off → `OFF_TOPIC`; top-3 phần còn lại làm bằng chứng
- [x] **Step 5: G1** - Jev `noul`; chặn → `INJECTION`, thông báo trả lời lại; G1 và bước 4 chạy song song để giảm độ trễ
- [x] **Step 6: L1 context** - câu hỏi, câu trả lời (trường riêng, đánh dấu là dữ liệu), nugget ≤5, chunk cha ≤5, top-3, 1 đoạn CV; prompt cố định versioned (`prompt_version` trong trace); không gửi tên/PII (NFR6)
- [x] **Step 7: Policy + response** - nhãn → policy (004) → thẻ kế + câu dẫn; điền `turn_evidences`, `retrieved_sources`, `next_question_sources`, `TurnTraceSummary`
- [x] **Step 8: Idempotency + lỗi** - cache LRU in-memory theo `request_id` (TTL ngắn, không lưu DB vì chứa quote) để retry không tốn tiền 2 lần; L1/G1 lỗi → `UNAVAILABLE`, không trả state nửa vời; tôn trọng deadline gRPC
- [x] **Step 9: Trace** - `turn_traces`: request_id hash, token, $, ms từng bước (embed/rerank/G1/L1/policy); OTel span mỗi bước
- [x] **Step 10: BuildReport** - gọi report (004) + nạp `ChunkRef` cho tài liệu ôn
- [x] **Step 11: Fixture thẻ** - seed ~3 kỹ năng × 5 thẻ viết tay (có probe/diagnose) để chạy e2e trước plan 006 *(fixture thẻ hiện nằm trong bộ test; ngân hàng thẻ thật chờ pilot Plan 006)*
- [x] **Step 12: Test** - e2e gRPC với fake model: lượt đúng/sai/ngược/lạc đề/injection/2 lần chặn, hết 15 lượt, schema_version sai, deadline ngắn

---

## 3. Verification Checklist
- [x] `pytest -q` pass; `ruff check . && mypy src` sạch
- [ ] CI xanh *(chưa chạy — chờ push PR)*
- [ ] Manual: Interview-service `AI_FAKE=0` chạy 1 phiên đủ tới báo cáo trên thẻ fixture
- [ ] Manual: đo p95 20 lượt với model thật, ghi vào `eval/runs/<run_id>/` (không ghi số vào docs)

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `application/session/{lead_in,grade_context,conduct_turn,service}.py`, `api/grpc/session_servicer.py`, `infrastructure/postgres/trace_repo.py`, `tests/application/session/test_online_turn.py`, `tests/api/test_session_servicer.py`
- **Notes**: All Plan 005 unit, e2e gRPC, and Clean Architecture layer tests pass; ruff & mypy clean.
