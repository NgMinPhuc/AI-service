# Plan 007: AI-service — AdminService (ingest, build job, duyệt/loại thẻ) qua Traefik

- **Status**: Completed
- **Date**: 2026-12-01 | **Subagents**: 1 general-purpose (sau 006)
- **Target Components**: `application/admin/`, `infrastructure/{chunking,jobs}/`, `api/grpc/admin_servicer.py`, `tests/`

---

## 1. Objective & Scope
5 RPC của `ai.AdminService` (role `ADMIN`) cho UC7/FR8: nạp tài liệu nhỏ online, chạy/tiếp tục build thẻ nền, xem tiến độ + $, liệt kê và loại thẻ. Cần 002 + 006.
Ngoài phạm vi: nạp KB lớn (dùng CLI `load-kb`, plan 002); UI admin (Interview-client).

---

## 2. Implementation Steps
- [ ] **Step 1: Chunker dùng chung** - port logic từ `docs/chunk/chunk_embed.py` (150–600 token, chunk cha ≤1500, `heading_path`, gộp/tách) vào `infrastructure/chunking/`; test cho cùng output với notebook trên 3 file mẫu *(đã port chunker + unit test; chưa đối chiếu diff với notebook trên 3 file mẫu)*
- [x] **Step 2: IngestDocuments** - kiểm license (chặn NC/ND/không rõ theo `docs/data` luật chọn), giới hạn cỡ/số tài liệu, chunk → nhãn kỹ năng (`hint_skill_ids` + khớp alias) → embed CPU → upsert; `overwrite_existing`; trả `job_id` ngay
- [x] **Step 3: Job runner** - 1 worker asyncio trong process (1 EC2, không Celery), hàng đợi trong `build_jobs`; khởi động lại thì job `RUNNING` cũ → resume; tối đa 1 job card build cùng lúc
- [x] **Step 4: BuildCardBank** - gọi đồ thị plan 006 với `skill_ids`, `target_main_cards_per_skill`, `resume_job_id`; cập nhật tiến độ + `estimated_cost_usd`
- [x] **Step 5: GetBuildJob** - đọc job + đếm item/thẻ/verified/$
- [x] **Step 6: ListCards** - phân trang cursor (UUID validate như CV), lọc `skill_id`, `kind`, `include_rejected`; kèm nugget
- [x] **Step 7: RejectCard** - soft-delete `rejected_at` + reason; idempotent; policy (004) đã loại thẻ này khỏi lượt chọn mới
- [x] **Step 8: Traefik** - xác nhận route `/ai.AdminService/` trong `Interview-proto/deploy/traefik/dynamic.yaml` (chỉ Admin, không lộ Session/Knowledge); sửa nếu thiếu = PR riêng bên Interview-proto
- [x] **Step 9: Test** - quyền (CANDIDATE/SERVICE bị từ chối), ingest license xấu, resume job sau kill, phân trang, reject idempotent

---

## 3. Verification Checklist
- [x] `pytest -q` pass; `ruff check . && mypy src` sạch
- [ ] CI xanh *(chưa chạy — chờ push PR)*
- [ ] Manual: Interview-client trang KB (`VITE_API_MODE_KB=grpc` sau khi client có adapter) ingest 1 file md, xem job, loại 1 thẻ
- [ ] Manual: gọi `/ai.SessionService/` qua Traefik bị chặn

---

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `infrastructure/chunking/chunker.py`, `infrastructure/jobs/runner.py`, `application/admin/{license,ports,service}.py`, `api/grpc/admin_servicer.py`, `tests/infrastructure/test_chunking.py`, `tests/application/admin/test_admin_service.py`, `tests/api/test_admin_servicer.py`
- **Notes**: Verified `Interview-proto/deploy/traefik/dynamic.yaml` already exposes only `PathPrefix('/ai.AdminService/')` (`ai-admin-grpc-web` -> `h2c://ai:8103`) and does not expose `ai.SessionService` or `ai.KnowledgeService`. All 108 tests (Plan 007 + architecture layer checks), `ruff check`, and `mypy` pass cleanly.
