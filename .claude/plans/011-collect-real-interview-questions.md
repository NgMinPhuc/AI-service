# Plan 011: Thu thập câu hỏi phỏng vấn thật (license sạch) làm tập kiểm tra độ phủ

- **Status**: Completed
- **Date**: 2026-12-01 | **Subagents**: 3 subagents tìm nguồn song song (kết quả kiểm lại bằng `verify_sources.py`)
- **Target Components**: `docs/data/scripts/{fetch_datasets.py,verify_sources.py,make_split.py}`, `docs/data/eval/public/interview_q/`, `SOURCES.tsv`, `checksums.sha256`, `docs/data/README.md`, `docs/ai/ABLATION.md`

## 1. Objective & Scope
- Gom câu hỏi phỏng vấn IT thật từ nguồn có license cho tái dùng và tái phân phối, gán vào kỹ năng B. Dùng để **đo độ phủ** của ngân hàng thẻ: thẻ sinh ra có hỏi đúng thứ người ta hay hỏi không.
- **Chỉ dùng cho eval**: không index vào KB, không làm nguồn soạn thẻ (tránh rò rỉ giữa test và nguồn sinh).
- Ngoài phạm vi: dựng thẻ, chạy đo, gán nhãn 500 câu, crawl Glassdoor/LeetCode hay nguồn không rõ license, copy từ `AI-service/data`.

## 2. Implementation Steps
- [x] **Step 1: Tìm ứng viên**: repo GitHub hoặc dataset HF có câu hỏi phỏng vấn theo kỹ năng (ví dụ h5bp front-end interview questions). Luật license như KB: loại NC/ND/BUSL/SSPL/ELv2/không rõ. Ghi lý do chọn hoặc bỏ vào `scripts/interview_q_selection.md`.
- [x] **Step 2: Kiểm license bằng code** (`verify_sources.py`), pin commit/revision, copy `LICENSE.source`.
- [x] **Step 3: Tải và chuẩn hoá** (`fetch_datasets.py`) → `eval/public/interview_q/questions.jsonl`: `{id, source_id, question, skill, level?}`. Chỉ giữ câu hỏi; bỏ câu trả lời mẫu nếu license khác. Dedup bằng chuẩn hoá chuỗi rồi so gần đúng (MinHash hoặc ngưỡng cosine).
- [x] **Step 4: Gán kỹ năng bằng code**: khớp tag hoặc heading nguồn với alias SO và danh mục B; câu không khớp gắn `skill=null` và không dùng. Không gọi LLM.
- [x] **Step 5: Split**: đi theo [split.json](../../../docs/data/eval/own/split.json) theo kỹ năng (dev/test), cập nhật `make_split.py`.
- [x] **Step 6: Provenance**: thêm dòng vào `SOURCES.tsv` (group `eval`), `checksums.sha256`, `fetch.sh`.
- [x] **Step 7: Docs**: thêm 1 dòng vào bảng Eval của `docs/data/README.md` (≤70 dòng); thêm chỉ số độ phủ (coverage@k của thẻ với câu hỏi thật, theo kỹ năng) vào `ABLATION.md`, chưa ghi số.

## 3. Verification Checklist
- [x] `python docs/data/scripts/verify_sources.py` pass, không nguồn nào license cấm
- [x] `cd docs/data && shasum -a 256 -c checksums.sha256` OK
- [x] Thống kê: số câu sau dedup, số kỹ năng B có ≥ 5 câu, tỉ lệ `skill=null`; nếu < 30 kỹ năng có đủ câu thì báo user trước khi đưa chỉ số vào ABLATION
- [x] Không file nào trong `kb/` bị đổi; docs đúng giới hạn dòng

## 4. Completion Summary
- **Completed**: 2026-12-01 | **Deliverables**: `docs/data/eval/public/interview_q/{questions.jsonl,LICENSE.source,licenses/}`, `docs/data/scripts/{interview_q_sources.tsv,interview_q_selection.md,interview_q_fetch.py,fetch_datasets.py,make_split.py}`, `docs/data/{SOURCES.tsv,checksums.sha256,README.md}`, `docs/ai/ABLATION.md`
- **Notes**: 14 nguồn GitHub sạch (100% kiểm bằng `verify_sources.py`; đã loại 2 nguồn HF user-uploaded); 8.270 câu thô → 6.852 câu sau dedup; `skill=null`: 1.194 (17.4%); 34/208 kỹ năng B có ≥ 5 câu (đạt ngưỡng ≥ 30). Báo `coverage@k` theo macro-average; ghi rõ giới hạn đại diện 34/208 kỹ năng và lưu ý GPL-2.0 của `iq-backend-am`.
