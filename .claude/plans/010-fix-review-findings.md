# Plan 010: AI-service — sửa 13 lỗi review plan 001–009, đưa trạng thái plan về đúng, commit + PR

- **Status**: In Progress (PR open, awaiting CI)
- **Date**: 2026-12-01 | **Subagents**: 4 general-purpose song song (A/B/C/D, worktree), rồi main agent
- **Target Components**: `domain/{models,policy}`, `infrastructure/{bedrock,postgres,retrieval,jobs,config}`, `application/{session,card_build}`, `main.py`, `cli.py`, `scripts/`, `eval/`, `migrations/0004_*`, `.claude/plans/001–009`

---

## 1. Objective & Scope
Sửa các lỗi đã kiểm lại ở review 2026-12-01 để code khớp RAG_DESIGN / POLICY / LLM_CALLS; mỗi lỗi có test hồi quy fail trước khi sửa. Ngoài phạm vi: chạy model thật (pilot 006 step 10–11), dựng EC2, viết runner ablation thật (chỉ sửa trạng thái 009).

---

## 2. Implementation Steps
**Nhóm A — nhãn model + chi phí** (agent A)
- [x] **A1: L3 đủ 4 nhãn** - `L3Verdict` = supported/unsupported/contradicted/insufficient, bỏ `partial`; `verifier.py` map 1-1; `nodes.py` route dùng nhãn thật (bỏ heuristic term-overlap → contradicted)
- [x] **A2: L1 đúng nhãn** - `L1Label` = covered/partial/missing/contradicted/out_of_evidence; sửa `claude.py`, fakes; một nguồn enum cho cả `grade_context`
- [x] **A3: `llm_usage` đủ cột** - ghi kind, latency_ms, job_id, trace_id, call_id (migration 0004 nếu thiếu cột); Jev G1 cũng ghi kèm trace_id

**Nhóm B — lượt online + policy** (agent B)
- [x] **B1: 1 embed/lượt** - `HybridRetriever.search` nhận `query_vector` tuỳ chọn; `conduct_turn` truyền vector đã embed; test đếm đúng 1 lời gọi embed
- [x] **B2: Trace best-effort** - lỗi ghi `turn_traces` chỉ log WARN, vẫn trả kết quả và cache theo `request_id`
- [x] **B3: Thứ tự hành động** - diagnose → probe → advance trước; switch_skill (Var < 0,02 / T_max / hết thẻ) chỉ khi không còn diagnose/probe đúng POLICY §3
- [x] **B4: Hết thẻ → switch** - `picker.pick` trả `None` khi mọi thẻ khớp đã hỏi trong phiên; chỉ dùng lại thẻ phiên trước khi kho cạn (POLICY "trừ khi hết thẻ")

**Nhóm C — workflow thẻ + admin jobs** (agent C)
- [x] **C1: `build-cards` chạy thật** - dựng deps từ config, gọi `CardBuildRunner`; `node_plan` dùng `plan_targets` (mục từ chunk tier B, theo split, tới ≥N thẻ chính); vẫn chặn khi chưa có `--confirm-cost`
- [x] **C2: Retrieve rộng thật** - `node_revise` thay chunk yếu nhất bằng chunk mới đã rerank, không append rồi cắt
- [x] **C3: Job runner** - 1 worker + hàng đợi có trần; `main.py` gọi `resume_running_jobs` lúc khởi động và `drain()` khi tắt; `target_main_cards_per_skill` truyền vào graph; budget vượt → job FAILED có lý do

**Nhóm D — retrieval, prod, eval** (agent D)
- [x] **D1: Lọc mục an toàn** - escape `%`/`_`, khớp `= prefix OR LIKE prefix || ' > %'`; escape cú pháp BM25 cho câu trả lời (hoặc dùng API term query của ParadeDB); test với `A > B` vs `A > BC`, câu có `:"()*`
- [x] **D2: Prod fail-closed** - `APP_ENV` không mặc định `dev` (thiếu → lỗi khởi động); `.env.example` + ghi chú compose `APP_ENV=prod`
- [x] **D3: Script** - checksum theo basename (`cd` vào thư mục dump); restore bắt buộc có `.sha256` (`--skip-verify` mới bỏ); `pg_restore --exit-on-error --single-transaction`; smoke assert guard chặn injection, exit ≠ 0 khi fail
- [x] **D4: Eval trung thực** - runner thiếu adapter thật thì báo `NotImplemented` rõ thay vì đọc kết quả có sẵn; liệt kê A-row chưa có config/runner trong README `eval/`

**Main agent**
- [x] **M1: Trạng thái plan** - sửa Status/checkbox 001–009 theo thực tế (CI chưa chạy; 002 step 9 chỉ mock; 005 fixture chỉ trong test; 007 chunker chưa so notebook; 009 → In Progress)
- [x] **M2: Gộp + review** - merge 4 worktree, chạy full test, review chéo diff
- [x] **M3: Commit + PR** - kiểm `git status` không có `.env*`/`.kaggle` (đã ignore), commit `-s` trên `feat/foundation`, PR → `dev`, để CI chạy

---

## 3. Verification Checklist
- [x] `.venv/bin/python -m pytest -q` pass (250 passed), có test hồi quy cho từng lỗi A1–D4
- [x] `ruff check . && mypy src eval` sạch
- [ ] CI xanh trên PR *(đang chờ CI chạy sau khi mở PR)*
- [x] Manual: grep không còn `missed`, `off_topic` trong `L1Label`, `partial` trong `L3Verdict`

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: All 13 review findings (A1–D4) fixed with regression tests, `migrations/0004_*`, `eval/README.md`, plan statuses 001–010 updated, committed (`-s`) on `feat/foundation` and PR opened.
- **Notes**: Local verification clean (`ruff check .`, `mypy src eval`, `250 passed`). Awaiting CI run on PR.
