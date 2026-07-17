# Hệ Thống RAG (Retrieval-Augmented Generation)

Trọng tâm của AI Service không phải là tạo ra một mô hình mới, mà là cung cấp cho một mô hình có sẵn (Gemini 1.5) một kho tàng kiến thức IT chuẩn xác. Kỹ thuật này gọi là RAG.

Với RAG, AI Service sẽ không "bịa" ra kiến thức (Hallucination) mà sẽ đọc từ sách vở/câu hỏi mẫu do chính hệ thống MyDream cung cấp.

---

## 1. Thành Phần Cấu Tạo (Advanced RAG Components)

Ứng dụng sử dụng **Spring AI** để điều phối các thành phần theo chuẩn **Advanced RAG**:

1.  **Document Loader & Text Splitter:** Quét và băm nhỏ các file PDF/Markdown chứa kiến thức IT (Chunks khoảng 500-1000 ký tự).
2.  **Embedding Model (`text-embedding-004`):** Đưa chunk text vào model của Google để mã hóa thành vector số học.
3.  **Hybrid Database (Qdrant & Neo4j):** 
    *   `Qdrant`: Lưu trữ Vector để tìm kiếm theo ngữ nghĩa (Semantic Search).
    *   `Neo4j`: Lưu trữ các thực thể và mối quan hệ để tìm kiếm theo Đồ thị tri thức (Graph Search).
4.  **Re-ranking Model:** Sử dụng một mô hình Cross-Encoder chuyên biệt để chấm điểm và sắp xếp lại độ chính xác của các tài liệu tìm được trước khi đưa cho LLM.

*(Lưu ý: Quá trình 1-2-3 gọi là quá trình Ingestion, diễn ra ngầm 1 lần khi hệ thống nạp dữ liệu).*

---

## 2. Luồng Sinh Câu Hỏi Phỏng Vấn (RAG Flow)

Khi User bắt đầu buổi phỏng vấn (Ví dụ: Phỏng vấn vị trí Backend Developer, skill Java):

1.  **Retrieval (Truy xuất Hybrid & GraphRAG):** 
    *   AI Service nhận yêu cầu: *"Tạo câu hỏi Java mức độ Senior về Design Pattern"*.
    *   **Vector Search:** Truy vấn vào **Qdrant DB** để tìm ra các khối kiến thức sát nghĩa.
    *   **Graph Search:** Truy vấn vào **Neo4j DB** để tìm ra mối quan hệ: `[Java] -> IMPLEMENTS -> [Design Pattern] -> INCLUDES -> [Singleton]`.
    *   **Re-ranking:** Đưa toàn bộ tài liệu tìm được qua mô hình Re-ranker để chọn ra 3-5 khối kiến thức có giá trị nhất, loại bỏ các kết quả nhiễu.
2.  **Augmentation (Tăng cường Prompt):**
    *   AI Service gộp 3 khối kiến thức vừa tìm được vào chung với System Prompt.
    *   *Prompt mẫu:* "Bạn là chuyên gia phỏng vấn. Hãy sử dụng những kiến thức sau đây để đặt câu hỏi: [Kiến thức 1], [Kiến thức 2]. Yêu cầu: Câu hỏi phải thực tế."
3.  **Generation (Sinh văn bản):**
    *   Gửi toàn bộ Prompt (đã kèm ngữ cảnh) lên **Gemini 1.5 Flash**.
    *   Gemini trả về câu hỏi phỏng vấn hóc búa, chuẩn xác 100% theo tài liệu của hệ thống.

---

## 3. Luồng Đánh Giá Câu Trả Lời (Chat Evaluation)

Tương tự khi User trả lời:

1.  Truy xuất tài liệu: Tìm kiếm "Đáp án chuẩn" (Reference Answer) từ Qdrant và Neo4j.
2.  Prompt: *"Đáp án chuẩn là [X]. Thí sinh trả lời là [Y]. Hãy chấm điểm thí sinh trên thang 10 và chỉ ra lỗi sai"*.
3.  Gemini: Đọc hiểu và xuất ra điểm số + nhận xét một cách cực kỳ công tâm. Tốc độ < 500ms.

---

## 4. Kiểm Định Học Thuật (Evaluation Framework)

Để chứng minh tính đúng đắn trong môi trường học thuật (Đồ án tốt nghiệp), AI Service tích hợp framework đánh giá **RAGAS** hoặc **TruLens**:
*   Mỗi khi LLM trả về câu hỏi hoặc nhận xét, Evaluation Framework sẽ chạy nền để tính điểm 3 chỉ số:
    *   **Context Relevance:** Tài liệu lấy từ DB lên có thực sự liên quan đến câu hỏi không?
    *   **Answer Faithfulness:** LLM có bịa ra kiến thức ngoài tài liệu không (Hallucination rate)?
    *   **Answer Relevance:** Câu trả lời có giải quyết đúng vấn đề không?
*   Các chỉ số này sẽ được log lại thành Metrics để vẽ biểu đồ báo cáo cho hội đồng, chứng minh hệ thống AI là đáng tin cậy và có cơ sở khoa học vững chắc.
