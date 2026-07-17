# Kiến Trúc — AI Service

Khác với định kiến "làm AI phải dùng Python", AI Service trong hệ thống MyDream được thiết kế bằng **Java** để đồng bộ 100% với hệ sinh thái Microservices hiện tại, nhờ vào sự ra đời của dự án **Spring AI**.

Dự án là hệ thống web toàn diện xây dựng theo kiến trúc Microservices, cho phép ứng viên làm bài tập phỏng vấn thông qua hai con đường riêng biệt, kết hợp với các mô hình AI phụ trợ (Sidekicks) chuyên sâu tự huấn luyện.

---

## 1. Hai Luồng Phỏng Vấn (Interview Paths)

### Path 1 - Topic-Based (RAG + LLM)
Tập trung vào việc ôn luyện kiến thức nền tảng CS: OOP, DSA, Java Core, Golang, Databases, System Design.

*   **Quy trình:**
    1. User chọn topic và level từ bảng.
    2. Hệ thống dùng **RAG** để retrieve kiến thức từ Knowledge Base (Qdrant).
    3. **LLM (Gemini 1.5 Flash)** sinh câu hỏi dạng đàm thoại (conversational) từ nguồn kiến thức đó.
*   **Đánh giá (Evaluation):** RAG lấy các câu trả lời mẫu (model answers), LLM thực hiện chấm điểm và cung cấp feedback. (Được bảo vệ tính đúng đắn bởi Module Hallucination Detector).

### Path 2 - JD-Based (RAG + Multimodal LLM + NER)
Tập trung vào chuẩn bị cho một công việc cụ thể: User upload Job Description (JD).

*   **Quy trình:**
    1. Người dùng upload bản JD. Hệ thống sử dụng **Gemini 1.5 Pro (Multimodal)** để đọc và trích xuất nội dung văn bản thô.
    2. **[Cải tiến]** Văn bản thô được gửi sang **Module IT-Specific NER** (chạy trên Google Colab GPU) để bóc tách chính xác tuyệt đối các thực thể IT (Languages, Frameworks, Experience) thành cấu trúc JSON.
    3. Hệ thống dùng chuẩn JSON này kết hợp **RAG** để retrieve kiến thức đặc thù theo skill từ Knowledge Base.
    4. **LLM** sinh các câu hỏi tùy chỉnh (customized) bám sát hoàn toàn vào JSON skill đó.
*   **Đánh giá (Evaluation):** RAG lấy các best practices. LLM chấm điểm trong ngữ cảnh của JD và cung cấp Job Fit Score.

---

## 2. Hạ Tầng Thống Nhất (Unified Infrastructure)

*   **RAG:** Vector database **Qdrant** chứa hơn 1000+ câu hỏi và các best practices.
*   **Core LLM:** **Google Gemini (Miễn phí qua AI Studio)** đảm nhiệm luồng xử lý chính (tư duy, sinh câu hỏi, chấm điểm).
*   **AI Sidekicks (Fine-tuned):** Các mô hình mã nguồn mở nhỏ được huấn luyện riêng (Fine-tune) chạy độc lập trên **Google Colab (GPU T4/TPU)** phục vụ các tác vụ đặc thù (Bóc tách thực thể, Chống ảo giác) để hỗ trợ khuyết điểm của luồng chính.

---

## 3. Mẫu Kiến Trúc (Architectural Pattern)

Hệ thống tuân thủ **Kiến Trúc Lục Giác (Hexagonal Architecture)**. 

### Sơ Đồ Phân Vùng (Tree Structure)

```text
├── java
│   └── com
│       └── mydream
│           └── ai_service
│               ├── api                             ← PRIMARY ADAPTERS (Nhận gRPC)
│               │
│               ├── application                     ← APPLICATION HEXAGON (CQRS UseCases)
│               │   ├── rag
│               │   │   └── usecase
│               │   └── vision
│               │       └── usecase
│               │           └── ExtractJdInfoUseCase.java (Gọi Gemini & gọi sang Colab NER)
│               │
│               ├── domain                          ← DOMAIN HEXAGON (Lõi nghiệp vụ)
│               │
│               └── infrastructure                  ← SECONDARY ADAPTERS (Kết nối AI & DB)
│                   ├── ai
│                   │   ├── gemini                  ← Tích hợp Google Gemini API
│                   │   └── colab_sidekicks         ← HTTP Client gọi sang Google Colab APIs
│                   │       ├── NerClient.java
│                   │       └── GuardrailClient.java
│                   └── vector_db
│                       └── qdrant                  ← Tích hợp Qdrant DB
```

---

## 4. Các Cải Tiến Nghiên Cứu Học Thuật (Research Features)

Để gia tăng hàm lượng nghiên cứu (Academic Value) cho đồ án, hệ thống thiết kế tích hợp các mô hình tự huấn luyện (Fine-tuned) qua môi trường Google Colab:

*   **Ưu tiên 1 (Đang triển khai): IT-Specific NER (Named Entity Recognition) cho JD:** 
    *   Sử dụng mô hình BERT tự fine-tune trên dữ liệu tuyển dụng IT.
    *   *Nhiệm vụ:* Ép dữ liệu JD lộn xộn từ Gemini thành JSON có cấu trúc tĩnh (Tags, Frameworks, Levels) nhằm khắc phục điểm yếu trả về format lung tung của GenAI, giúp RAG query chính xác 100%.
*   **Ưu tiên 2 (Mở rộng): Hallucination Detector / RAG Guardrail:**
    *   Sử dụng mô hình Cross-Encoder tự fine-tune (Tác vụ NLI).
    *   *Nhiệm vụ:* Hoạt động như một màng lọc kiểm duyệt cuối cùng. Đối chiếu lời nhận xét của Gemini với tài liệu gốc từ Qdrant để chặn đứng hiện tượng LLM "ảo giác" hoặc "xu nịnh" ứng viên, đảm bảo tính đúng đắn học thuật tuyệt đối.

---

## 5. Giao Tiếp Của AI Service

*   **Đầu vào:** gRPC (Bidirectional Streaming) từ Interview Service.
*   **Cơ sở dữ liệu (Polyglot Persistence):** PostgreSQL, MongoDB, MinIO, Qdrant (Vector DB), Redis.
