# Plan 012: Bổ sung câu hỏi phỏng vấn thật cho 30 kỹ năng pilot

- **Status**: Completed
- **Date**: 2026-12-01 | **Subagents**: 2–3 Sonnet low tìm nguồn song song (kết quả kiểm lại bằng `verify_sources.py`)
- **Target Components**: `docs/data/scripts/{interview_q_sources.tsv,interview_q_selection.md,interview_q_fetch.py,make_split.py}`, `docs/data/eval/public/interview_q/`, `SOURCES.tsv`, `checksums.sha256`, `docs/data/README.md`

## 1. Objective & Scope
- Tiếp plan 011: sửa 2 nguồn ra 0 câu và lấp 14 kỹ năng pilot đang có 0 câu, để cả 30 kỹ năng pilot (top 30 `taxonomy/b_ranking.tsv`) có ≥ 5 câu. Giới hạn số câu mỗi kỹ năng để giảm lệch (Java chiếm 64%).
- Ngoài phạm vi: kỹ năng ngoài pilot 30, nguồn HF tự upload không rõ gốc, crawl web, dựng thẻ, chạy đo coverage.

## 2. Implementation Steps
- [x] **Step 1: Sửa lỗi 0 câu** của `iq-reactjs`, `iq-node-go`: tìm chỗ hỏng (parse heading/README hay map kỹ năng) trong `interview_q_fetch.py`, sửa, chạy lại.
- [x] **Step 2: Tìm nguồn** cho 14 kỹ năng: python, mysql, csharp, kubernetes, bash-shell, mongodb, php, sql-server, gcp, redis, cpp, jquery, c, elasticsearch. Chỉ repo GitHub (để `verify_sources.py` kiểm được), luật license như plan 011. Ghi chọn/bỏ vào `interview_q_selection.md`.
- [x] **Step 3: Kiểm license bằng code** (`verify_sources.py scripts/interview_q_sources.tsv`), pin commit, copy `LICENSE.source`.
- [x] **Step 4: Tải, chuẩn hoá, dedup, gán kỹ năng** bằng pipeline có sẵn; không gọi LLM.
- [x] **Step 5: Cap mỗi kỹ năng ≤ 100 câu**: lấy mẫu có seed cố định, ưu tiên trải đều theo nguồn. Giữ bản đầy đủ `questions_full.jsonl`, bản đã cap là `questions.jsonl`.
- [x] **Step 6: Split + provenance**: `make_split.py` theo `split.json`; cập nhật `SOURCES.tsv`, `checksums.sha256`, `fetch.sh`.
- [x] **Step 7: Docs**: sửa dòng `interview_q` trong `docs/data/README.md` (số nguồn, số câu, số kỹ năng pilot đạt ≥ 5).

## 3. Verification Checklist
- [x] `python3 -I docs/data/scripts/verify_sources.py docs/data/scripts/interview_q_sources.tsv` toàn OK
- [x] `cd docs/data && shasum -a 256 -c checksums.sha256` OK
- [x] Mọi nguồn trong `SOURCES.tsv` (`iq-*`) có ≥ 1 câu trong `questions.jsonl`
- [x] Thống kê: số kỹ năng pilot ≥ 5 câu (mục tiêu 30/30), tỉ lệ nguồn lớn nhất, số kỹ năng dev/test. Kỹ năng nào không tìm được nguồn sạch thì liệt kê và báo user, không hạ luật license
- [x] `kb/` không đổi; README ≤ 70 dòng

## 4. Completion Summary
- **Completed**: 2026-12-02 | **Deliverables**: 26 nguồn GitHub đã pin commit & kiểm license (`interview_q_sources.tsv`), `questions_full.jsonl` (8.373 câu), `questions.jsonl` (4.173 câu sau cap ≤ 100/kỹ năng, seed `20261201`), `SOURCES.tsv`, `checksums.sha256`, `interview_q_selection.md`, `docs/data/README.md`.
- **Notes**: Đạt **29/30** kỹ năng pilot ≥ 5 câu (48 kỹ năng B ≥ 5 câu; dev=11, test=33; nguồn lớn nhất `iq-java-vc` giảm còn 36,2%). Riêng `elasticsearch` không tìm được repo câu hỏi phỏng vấn tiếng Anh nào có license sạch nên giữ 0 câu theo đúng luật license.
