# Luồng Phân Tích Hình Ảnh JD (Vision LLM)

Thay vì dùng OCR (Nhận dạng ký tự quang học) truyền thống tốn thời gian cấu hình và hay lỗi font, AI Service sử dụng công nghệ tiên tiến nhất: **Vision LLM**.

Cụ thể, hệ thống sẽ sử dụng **Gemini 1.5 Pro** của Google thông qua bộ thư viện **Spring AI**.

---

## 1. Bài Toán (Vấn đề cần giải quyết)
*   Người dùng (Nhà tuyển dụng) có 1 tấm ảnh chụp màn hình tin tuyển dụng (Job Description) trên mạng.
*   Hệ thống cần đọc tấm ảnh đó, và tự động điền form tuyển dụng (Tên vị trí, Cấp độ, Danh sách kỹ năng cần test).

## 2. Luồng Hoạt Động (JD Extraction Flow)

1.  **Nhận Yêu Cầu:** API Gateway nhận file ảnh (`.jpg`, `.png`), lưu vào MinIO/S3 (hoặc giữ Base64), đẩy thông tin sang cho AI Service qua gRPC.
2.  **Đóng Gói Prompt:** AI Service (Spring Boot) sử dụng `Spring AI` để tạo một tin nhắn đa phương thức (Multimodal Message) gồm 2 thành phần:
    *   **Ảnh JD** (File nhị phân).
    *   **Lệnh (System Prompt):** *"Bạn là một chuyên gia nhân sự. Hãy đọc ảnh JD này và trích xuất thông tin. Trả kết quả bắt buộc theo định dạng JSON sau: `{ "job_title": "", "level": "Junior/Mid/Senior", "required_skills": ["", ""] }`"*
3.  **Gọi API:** Spring AI gửi gói tin qua Google Gemini 1.5 Pro API.
4.  **Nhận Kết Quả:** Gemini phân tích ảnh và trả về JSON thuần túy.
5.  **Ánh Xạ (Mapping):** Lớp `ExtractJdInfoUseCase` của AI Service sẽ dùng Jackson (`ObjectMapper`) để parse chuỗi JSON đó thành Object Java (`JdExtractionResult`).
6.  **Hoàn Tất:** Trả kết quả về cho hệ thống.

---

## 3. Tại sao Vision LLM lại ưu việt?
*   **Không cần trích xuất Text (No Text Parsing):** OCR truyền thống chỉ xuất ra được 1 đống chữ thô (Raw text). Lập trình viên phải viết vô số code Regex (Biểu thức chính quy) để dò xem chữ nào là "Java", chữ nào là "Senior". Vision LLM làm việc đó trong nháy mắt nhờ khả năng suy luận trí tuệ nhân tạo.
*   **Chống lỗi chính tả (Fault tolerance):** Ảnh bị mờ, chữ đè lên nhau OCR sẽ đọc sai. Vision LLM có thể đoán được ngữ cảnh để điền đúng từ.
