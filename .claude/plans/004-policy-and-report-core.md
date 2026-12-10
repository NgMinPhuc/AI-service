# Plan 004: AI-service — policy Beta, chọn hành động/thẻ, báo cáo (code thuần, 0 lời gọi model)

- **Status**: Completed
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (worktree), song song với 002, 003
- **Target Components**: `domain/policy/`, `application/session/{init,policy,report,proto_mapper}.py`, `infrastructure/postgres/card_bank.py`, `tests/domain/policy/`, `tests/application/session/test_policy_flow.py`

---

## 1. Objective & Scope
Hiện thực đúng [POLICY](../../../docs/ai/POLICY.md) bằng code thuần, test kỹ, để plan 005 chỉ còn ghép nối. Hằng số đều từ config (giá trị khởi đầu). Cần plan 001 (model domain + `CardBank` port).
Ngoài phạm vi: gọi L1/G1, truy xuất (plan 005); chỉnh hằng số trên dev set (plan 009).

---

## 2. Implementation Steps
- [x] **Step 1: Khởi tạo** - `init_state(profile, prior_asked, max_turns)`: skill_queue = kỹ năng JD xếp gap → trọng số JD → độ bất định; prior (2,1) nếu CV khai, (1,1) nếu không; dải độ khó theo `target_level`/mức JD; kỹ năng không có thẻ → `out_of_kb`; merge `previously_asked_card_ids`
- [x] **Step 2: Cập nhật Beta** - w core=1, detail=0,5; covered/partial/missing/contradicted đúng bảng; `out_of_evidence` không đổi Beta, ghi `study_chunk_ids`; một chunk tính 1 lần/kỹ năng (`seen_chunk_ids`)
- [x] **Step 3: Guard path** - off_topic / G1 chặn: không đổi Beta, không tính lượt, `REPEAT` cùng thẻ; chặn 2 lần liên tiếp → mọi nugget `missing`, đi tiếp
- [x] **Step 4: Chọn hành động** - thứ tự diagnose → probe → advance (độ khó +1 trong dải) → switch_skill (Var < 0,02, T_max=4, hết thẻ) → end (hết kỹ năng hoặc 15 lượt)
- [x] **Step 5: Chọn thẻ** - `CardBank.pick(skill, kind, difficulty, exclude_ids, parent/nugget)`: bỏ thẻ đã hỏi (phiên này + trước), bỏ thẻ `rejected_at`, trừ khi hết thẻ; snapshot nugget vào `ActiveCardState` (thẻ bị loại giữa phiên vẫn chạy)
- [x] **Step 6: Báo cáo** - điểm α/(α+β), CI 95% bằng `scipy.stats.beta.ppf`; nugget có/thiếu kèm quote; tài liệu ôn = chunk của nugget missing/contradicted + `study_chunk_ids`; `overall_score` = trung bình theo trọng số JD; liệt kê `out_of_kb`
- [x] **Step 7: Mapper proto** - `SessionState` ↔ domain, kiểm `schema_version` (sai → `FAILED_PRECONDITION`)
- [x] **Step 8: Test** - bảng test cho từng dòng POLICY; property test (deterministic randomized 200 seeds): α,β > 0, lượt ≤ max, không lặp thẻ khi còn thẻ; kịch bản 15 lượt tất định với `CardBank` in-memory

---

## 3. Verification Checklist
- [x] `pytest -q` pass (80 passed including `tests/architecture/test_layers.py`)
- [x] `ruff check` & `mypy` sạch trên toàn bộ file Plan 004
- [x] Manual: đối chiếu từng mục POLICY §1–§4 với test tương ứng

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `src/ai_service/domain/policy/{models,config,beta,engine,picker,__init__}.py`, `src/ai_service/application/session/{init,policy,report,proto_mapper,__init__}.py`, `src/ai_service/infrastructure/postgres/card_bank.py`, `tests/domain/policy/test_policy_rules.py`, `tests/application/session/test_policy_flow.py`
- **Notes**: `domain/policy/` thuần Python stdlib; `scipy.stats.beta.ppf` đặt tại `application/session/report.py`; `hypothesis` không cài trong `.venv` nên dùng property test tất định 200 seeds.
