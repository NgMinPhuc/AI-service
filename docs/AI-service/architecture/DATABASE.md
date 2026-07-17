# Cơ Sở Dữ Liệu — AI Service

Theo thiết kế Microservices, AI Service độc quyền quản lý dữ liệu liên quan đến phân tích Job Description (JD), lịch sử gọi LLM (quản lý chi phí) và bộ nhớ đệm (Cache) đánh giá LLM để tối ưu tốc độ và chi phí. Nó sử dụng mô hình Đa cơ sở dữ liệu (Polyglot Database) để tối ưu cho từng loại dữ liệu cụ thể.

---

## 1. PostgreSQL (`ai_service_db`)
Được sử dụng cho các dữ liệu có tính chất quan hệ chặt chẽ và phục vụ cho Observability, thống kê chi phí.

*   `llm_call_logs`: Ghi nhận mọi giao dịch gọi tới LLM.
    *   Các trường: `call_type` (GENERATE_QUESTION, EVALUATE_ANSWER, ANALYZE_JD), `model_name`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_ms`, `status`, `error_message`.
*   `qdrant_sync_logs`: Lưu lịch sử đồng bộ hóa vector.
    *   Các trường: `collection_name`, `operation` (upsert/delete/search), `vector_count`, `duration_ms`, `status`.

## 2. MongoDB (`ai_service_mongo`)
Được sử dụng để lưu các dữ liệu phi cấu trúc, phức tạp và dữ liệu cache tự động hết hạn (TTL).

*   `jd_analyzed`: Kết quả phân tích JD bất đồng bộ, lưu trữ vĩnh viễn.
    *   Cấu trúc: `analysis {title, company, skills[], yearsExperience, detectedLevel, levelConfidence, responsibilities[]}`.
*   `evaluation_cache`: Bộ nhớ đệm cho kết quả đánh giá LLM, giúp tiết kiệm chi phí ~90%.
    *   Cấu trúc: `questionHash + answerHash -> score, feedback`.
    *   Index: `{questionHash, answerHash}`, **TTL 7 ngày**.
*   `rag_retrieval_logs`: Lưu vết quá trình search vector, phục vụ debug.
    *   Cấu trúc: `queryType, collectionName, retrievedCount, scores[]`.
    *   **TTL 30 ngày**.

## 3. Qdrant (Vector DB)
Chứa các vector (768-dim, thuật toán Cosine, sử dụng mô hình `text-embedding-004`) phục vụ RAG.
Chủ yếu được Read (chỉ đọc) từ AI Service, việc seed data có thể qua luồng offline. Được kết hợp với Neo4j để thực hiện **Hybrid Search** (Tìm kiếm lai), tối ưu hóa cả ngữ nghĩa (vector) và liên kết tri thức (graph).

*   `cs_fundamentals_questions`: Dùng cho Path 1 (~10K vectors). Topics: OOP, DSA, Java, Golang, Database, System Design. Levels: FRESHER–SENIOR.
*   `jd_skills_knowledge`: Dùng cho Path 2 (~5K vectors). Topics: Java, Spring, AWS, Docker, K8s...

## 4. Neo4j (Graph DB)
Đóng vai trò lưu trữ **Đồ thị tri thức (Knowledge Graph)** phục vụ kiến trúc **GraphRAG**.
*   Các Node biểu diễn thực thể IT (Ví dụ: `Language`, `Framework`, `Design Pattern`).
*   Các Edge biểu diễn mối quan hệ (Ví dụ: `[Java] -> IMPLEMENTS -> [OOP]`).
*   Hỗ trợ AI truy vấn các câu hỏi có tính hệ thống cao, yêu cầu sự liên kết logic sâu sắc thay vì chỉ so khớp ngữ nghĩa.

## 5. MinIO (Object Storage)
Được cấu hình tương thích S3, lưu trữ các file JD người dùng tải lên (PDF, Image). Giới hạn 50MB/file.
*   Cấu trúc đường dẫn (Keys): 
    *   `job-descriptions/{userId}/{jdId}.pdf`
    *   `job-descriptions/{userId}/{jdId}_metadata.json`

## 6. Redis
Phục vụ lưu trữ tạm thời, có thể mở rộng cho tính năng Rate Limiting đặc thù của LLM hoặc cache kết quả ngắn hạn nếu cần.
