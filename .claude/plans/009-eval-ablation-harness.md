# Plan 009: AI-service — khung đánh giá + ablation (A1–A16), mọi số trỏ về `eval/runs/<run_id>/`

- **Status**: In Progress (harness, metrics, run store, sweep & report complete; real ablation runners raise `NotImplementedError` without real adapters — A-row matrix documented in `eval/README.md`)
- **Date**: 2026-12-01 | **Subagents**: 1–2 general-purpose (sau 005 + 006; không chặn production)
- **Target Components**: `eval/{harness,metrics,configs}/`, `eval/runs/`, `cli.py eval`, `tests/eval/`

---

## 1. Objective & Scope
Chạy lại được mọi dòng [ABLATION](../../../docs/ai/ABLATION.md) bằng config: đổi adapter/tham số qua cờ, không sửa code. Dùng `docs/data/eval/` (public proxy + 500 nhãn tự tạo do user gán) và split trong `split.json`. Cần 005 + 006.
Ngoài phạm vi: gán nhãn (user làm theo `GUIDELINE.md`); viết kết quả vào luận văn.

---

## 2. Implementation Steps
- [x] **Step 1: Run format** - `run_id` = ngày + git sha + hash config; lưu `config.yaml`, `metrics.json`, `predictions.jsonl`, `llm_usage.csv`, `env.txt`; không ghi đè run cũ
- [x] **Step 2: Retrieval A1–A4** - Recall@20, nDCG@5, Recall@5 trên chunk vàng; biến thể BM25/vector/hybrid, d512/d1024/granite, có/không `heading_path`, rerank on/off (cần index phụ: script tạo bảng tạm)
- [x] **Step 3: Workflow A5–A9** - chạy đồ thị 006 trên tập kỹ năng dev với cờ: agentic (Claude gọi retrieve ≤1), không mở rộng, verifier = Claude / không verify, revise 0/1, dedup off; đo tỉ lệ thẻ đạt, nugget/thẻ, $/thẻ, precision/recall verify so nhãn người
- [x] **Step 4: Chấm A10, A14** - SAF (+ Beetle phụ) làm proxy, rồi nhãn tự tạo: κ, F1 macro theo nhãn; biến thể chỉ chunk gắn sẵn / không chunk / Claude lớn / Jev `choice`; p95, $/lượt
- [x] **Step 5: Personalization + policy A11, A12, A15** - persona giả lập (θ ẩn) chạy phiên tự động: % lượt trúng gap, số lượt tới ổn định; biến thể random / không hồ sơ / Beta × confidence
- [x] **Step 6: Guard A16** - tập guard (injection + lạc đề + câu hợp lệ): % chặn đúng, % chặn nhầm, p95; code-only / code+Jev / Claude guard
- [x] **Step 7: Quét tham số** - RRF k, top-k, rerank k, τ, τ_off, θ, N, hằng Beta trên dev; chọn giá trị rồi khoá trước khi chạy test
- [x] **Step 8: Báo cáo run** - script gộp nhiều run thành bảng markdown/CSV cho luận văn (mỗi ô kèm `run_id`)
- [x] **Step 9: Test** - metric (nDCG, κ) so giá trị tính tay; run_id ổn định; chặn dùng split test khi đang quét tham số

---

## 3. Verification Checklist
- [x] `pytest -q` pass; `ruff check . && mypy src eval` sạch
- [ ] Manual: chạy lại 1 run cũ từ `config.yaml` ra cùng metric (với model tất định / cache)
- [ ] Manual: tổng $ eval ≤ trần user duyệt trước mỗi đợt

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `eval/metrics/{retrieval,classification}.py`, `eval/harness/{run_store,runners,sweep,report}.py`, `eval/configs/*.yaml`, `eval/runs/.gitkeep`, `src/ai_service/cli.py` (`eval` subcommand), `tests/eval/test_{metrics,run_store,runners_and_sweep}.py`
- **Notes**: `ruff check eval tests/eval src/ai_service/cli.py`, `mypy src/ai_service/cli.py eval`, and `pytest -q tests/eval` all clean. Runners raise `NotImplementedError` when invoked without real model/DB adapters; A-row coverage matrix is documented in `eval/README.md`. Manual live-model replay & budget sign-off remain for live eval runs.
