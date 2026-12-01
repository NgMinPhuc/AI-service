# Plan 003: AI-service — adapter Bedrock (Claude L1/L2, verifier L3, Cohere rerank) + Jev G1, chi phí

- **Status**: Completed (offline/mocked; live AWS/Jev checks deferred — AWS MCP not connected)
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (worktree), song song với 002, 004
- **Target Components**: `infrastructure/{bedrock,jev,cost}/`, `infrastructure/fakes/`, `migrations/0003_*`, `tests/infrastructure/`

---

## 1. Objective & Scope
Hiện thực các port model theo [LLM_CALLS](../../../docs/ai/LLM_CALLS.md) và ADR-0004/0006: Converse API, output JSON qua `toolSpec` (như CV L4), retry không vượt deadline, log token/$, trần chi phí. Cần plan 001.
Ngoài phạm vi: prompt nội dung chấm/soạn thẻ chi tiết (plan 005, 006); thư viện Bedrock dùng chung với CV (tạm copy pattern, tách sau).

---

## 2. Implementation Steps
- [x] **Step 1: Kiểm quyền model** — AWS MCP không kết nối trong môi trường hiện tại; đã dùng model ID mặc định cấu hình được từ `config.py` / `docs/ai/LLM_CALLS.md` (`anthropic.claude-haiku-5-5`, `anthropic.claude-sonnet-4-6`, `amazon.nova-pro-v1:0`, `cohere.rerank-v3-5:0`) kèm bảng giá cấu hình trong `infrastructure/cost/pricing.py`. Cần kiểm lại bằng AWS credentials thật trước khi chạy live.
- [x] **Step 2: Kiểm Jev** — tái sử dụng pattern `CV-service/src/cv_service/infrastructure/jev/client.py` (`typesafe-sdk==0.7.6`, lazy import `AsyncTypeSafeClient` + `Noul`, fail-closed khi thiếu điểm `noul`).
- [x] **Step 3: `BedrockClaudeClient`** — `generate_json` (`LLMClient`), `grade(GradeInput) → (GradeResult, TurnCost)` (L1 5 lớp + quote), `draft_card` & `revise_card` (L2); validate Pydantic, sai schema → retry 1 lần rồi raise `ExternalServiceError`.
- [x] **Step 4: `BedrockVerifierClient`** — L3 (`amazon.nova-pro-v1:0`), assert khác họ Claude/Anthropic lúc khởi động (`assert_non_claude_model`), trả `L3Verdict`.
- [x] **Step 5: `CohereReranker`** — Bedrock `bedrock-agent-runtime` `rerank`, `score_texts` trả điểm theo đúng thứ tự input + `rerank` cắt `top_n`.
- [x] **Step 6: `JevGuardClient` & `ClaudeGuardClient`** — G1 `noul` ngưỡng `warn`/`block` cấu hình được, fail-closed; kèm `ClaudeGuardClient` cho A16.
- [x] **Step 7: Deadline + retry** — `run_with_deadline_retry` với exponential backoff + jitter, chỉ retry lỗi throttling/5xx/timeout khi còn đủ thời gian theo deadline; không fallback âm thầm sang model khác.
- [x] **Step 8: Chi phí** — `pricing.py` + `CostTracker` (`UsageRecord` với `call_id`, `kind`, `model_id`, token, `$`, `latency_ms`, `job_id`, `trace_id`), chặn trần `$` ngày và trần `$` mỗi build job bằng `BudgetExceededError`; migration `migrations/0003_llm_usage_indexes.sql`.
- [x] **Step 9: Fake** — fake tất định (hash-based / in-memory) cho toàn bộ 10 domain ports trong `infrastructure/fakes/`.
- [x] **Step 10: Test** — unit tests với `botocore.stub.Stubber` cho Claude/Verifier/Reranker, tests cho Jev/Claude guard, CostTracker, Fakes, architecture layers + 3 `@pytest.mark.live` tests (skip mặc định trừ khi `RUN_LIVE_BEDROCK=1`).

---

## 3. Verification Checklist
- [x] `pytest -q` pass (91 passed, 3 live skipped); `ruff check` & `mypy` sạch trên toàn bộ module Plan 003
- [ ] Manual: `pytest -m live` local với credentials user tự đặt (`RUN_LIVE_BEDROCK=1`): mỗi adapter 1 lời gọi thật, có dòng `llm_usage`
- [x] Kiểm tra test log không chứa nội dung câu trả lời của user (`test_grade_parses_schema_and_records_cost`, `test_jev_guard_thresholds_and_no_pii_logging`)

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `infrastructure/bedrock/{retry,claude,verifier,reranker}.py`, `infrastructure/jev/client.py`, `infrastructure/cost/{pricing,tracker}.py`, `infrastructure/fakes/{models,repositories}.py`, `migrations/0003_llm_usage_indexes.sql`, `tests/infrastructure/test_{bedrock_claude,bedrock_verifier,bedrock_reranker,jev_guard,cost_tracker,fakes}.py`
- **Notes**: AWS MCP was not connected, so Step 1 live model permission/pricing check and `pytest -m live` remain manual follow-ups with real AWS/Jev credentials.
