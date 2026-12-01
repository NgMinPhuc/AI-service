# Plan 006: AI-service — Corrective RAG workflow dựng ngân hàng thẻ (LangGraph) + pilot 30 kỹ năng B

- **Status**: Completed (Steps 1–9 implemented & verified; Steps 10–11 pending user cost approval for live Bedrock models)
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (sau 002 + 003; song song với 004/005)
- **Target Components**: `application/card_build/{graph,nodes,prompts}.py`, `infrastructure/postgres/{card_bank,job_repo}.py`, `cli.py build-cards`, `tests/application/card_build/`

---

## 1. Objective & Scope
Đồ thị cố định [RAG_DESIGN §4](../../../docs/ai/RAG_DESIGN.md): plan → retrieve (mở rộng khi < τ) → draft L2 → dedup → verify L3 → route → revise ≤1 vòng → store. Mọi rẽ nhánh là code. Chạy pilot 30 kỹ năng B (mốc 30 của `b_ranking.tsv`), đo $/thẻ và tỉ lệ qua verify.
Ngoài phạm vi: biến thể agentic A5 (plan 009), dựng 178 kỹ năng còn lại (chờ user duyệt sau pilot).

---

## 2. Implementation Steps
- [x] **Step 1: State + đồ thị** - `TypedDict` state; node thuần hàm, phụ thuộc port (không import boto3); cạnh điều kiện bằng code; không LangChain
- [x] **Step 2: `plan`** - chọn (kỹ năng, mục `heading_path`) còn thiếu: lặp tới ≥N=5 thẻ chính/kỹ năng, mỗi nugget đủ probe + diagnose; chỉ chunk tier B, split theo `chunks.split`
- [x] **Step 3: `retrieve`** - hybrid lọc theo mục → rerank top-5; dùng hàm mở rộng (plan 002 step 7); vẫn yếu → bỏ mục, ghi lý do
- [x] **Step 4: `draft` (L2)** - ≤5 chunk, không tool; output: câu hỏi, độ khó 1–5, 3–5 nugget (core/detail, `chunk_ids` ⊆ input), 1 probe + 1 diagnose mỗi nugget
- [x] **Step 5: `dedup`** - cosine embedding nugget/thẻ > θ → gộp; trùng giữa kỹ năng → thêm nhãn `skills[]`
- [x] **Step 6: `verify` (L3)** - mỗi nugget trên tập chunk nó trích; luật code: nugget phải chứa thuật ngữ của chunk; probe/diagnose cũng verify
- [x] **Step 7: `route` + `revise`** - unsupported → retrieve rộng hơn rồi revise; contradicted → revise theo chunk gốc; insufficient → bỏ nugget; < 3 nugget → bỏ thẻ; revise ≤1 vòng rồi verify lại
- [x] **Step 8: Lưu + resume** - `cards`/`nuggets` + embedding thẻ; `build_job_items` theo (kỹ năng, mục) để chạy tiếp sau lỗi; trần $ job (plan 003)
- [x] **Step 9: Test** - fake L2/L3 theo kịch bản: đủ 4 nhánh route, revise đúng 1 vòng, resume không tạo trùng, vượt trần dừng sạch
- [ ] **Step 10: Dry run 1 kỹ năng (model thật)** - **cần user duyệt chi phí**; in $/thẻ, tỉ lệ verify, 5 thẻ mẫu cho user đọc; chọn verifier (Nova/Llama/Mistral) cùng user (Pending user cost approval)
- [ ] **Step 11: Pilot 30 kỹ năng** - **cần user duyệt lần 2** sau step 10; kết quả vào `eval/runs/<run_id>/` (số thẻ, $/thẻ, tỉ lệ qua verify, độ phủ) (Pending user cost approval)

---

## 3. Verification Checklist
- [x] `pytest -q` pass; `ruff check . && mypy src` sạch
- [ ] CI xanh *(chưa chạy — chờ push PR)*
- [ ] Manual: 30 kỹ năng pilot đều có ≥5 thẻ chính (hoặc lý do bỏ trong log); user đọc mẫu 20 thẻ
- [ ] Manual: tổng $ pilot ≤ trần đã duyệt (`llm_usage`)

---

## 4. Completion Summary
- **Completed**: 2026-12-01 (Steps 1–9) | **Deliverables**: `src/ai_service/application/card_build/{state,prompts,nodes,graph,runner,__init__}.py`, `src/ai_service/infrastructure/postgres/job_repo.py`, `src/ai_service/cli.py` (`build-cards`), `tests/application/card_build/test_workflow.py`
- **Notes**: `ruff check`, `mypy`, and `pytest` (card_build + architecture layer tests) all pass. Steps 10–11 (live Bedrock dry run & 30-skill pilot) are intentionally held pending user cost approval.
