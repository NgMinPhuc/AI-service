# Công Nghệ Sử Dụng (Tech Stack) — AI Service

Để giữ được sự đồng bộ với các Microservices khác trong hệ thống, tránh việc phải quản lý đa ngôn ngữ (Java, Go, Python), AI Service sẽ được xây dựng **100% bằng Java**. Tuy nhiên, để gia tăng hàm lượng nghiên cứu, chúng ta mở rộng tích hợp thêm hệ sinh thái Python thông qua Google Colab cho các tác vụ Fine-tuning chuyên sâu.

---

## 1. Nền Tảng Lõi (Core Framework) - Java
*   **Ngôn Ngữ:** `Java 17` (Giống Identity và Interview).
*   **Web Framework:** `Spring Boot 4.1.0`.
*   **AI Framework:** **`Spring AI`** (Framework chính chủ của Spring, trừu tượng hóa các khái niệm Prompt, Model để Java kết nối LLM dễ dàng).
*   **Giao Tiếp Mạng:** `grpc-spring-boot-starter` cho luồng nội bộ nội bộ (Port 8103). Sử dụng `WebClient` hoặc `RestTemplate` để gọi HTTP/REST sang Google Colab.

## 2. Mô Hình AI Chính (Miễn phí 100% qua Google AI Studio)
*   **Gemini 1.5 Flash (Dành cho Path 1 & Đàm thoại):**
    *   Tốc độ phản hồi cực nhanh, dùng cho sinh câu hỏi đàm thoại, chấm điểm câu trả lời ở luồng Topic-Based.
*   **Gemini 1.5 Pro (Dành cho Path 2 & Đọc ảnh JD):**
    *   Mô hình đa phương thức (Multimodal) dùng để đọc trực tiếp ảnh chụp Job Description (JD).
*   **Embedding Model:** `text-embedding-004` (Của Google).
    *   Dùng để biến chữ viết thành các vector số học lưu vào Qdrant DB.

## 3. Hệ Sinh Thái Nghiên Cứu (Research/Fine-tuning) - Python & Colab
Khu vực này phục vụ cho các mô hình phụ trợ tự huấn luyện (AI Sidekicks), giúp đồ án giải quyết những hạn chế của GenAI thông thường, đạt điểm tối đa về hàm lượng công nghệ:
*   **Môi trường huấn luyện:** Google Colab (sử dụng tài nguyên GPU T4 hoặc TPU v5e-1).
*   **Thư viện Huấn luyện (Fine-tune):** Hugging Face `Transformers`, `Datasets`, `PyTorch`.
*   **Model IT-Specific NER (Ưu tiên 1 - Xử lý JD):** 
    *   Dùng `bert-base-cased` hoặc `vinai/phobert` (JD tiếng Việt) fine-tune cho tác vụ Token Classification. 
    *   *Mục đích:* Biến văn bản thô của JD thành JSON kỹ năng có cấu trúc tuyệt đối để query chính xác.
*   **Model Hallucination Detector (Ưu tiên 2 - Cổng kiểm duyệt):** 
    *   Dùng `DeBERTa-v3` fine-tune cho tác vụ Natural Language Inference (Cross-Encoder). 
    *   *Mục đích:* Đánh giá tính chân thực của câu trả lời AI so với "phao" chuẩn trong Qdrant.
*   **Triển khai (Serving):** Đóng gói model chạy bằng `FastAPI` trên Colab và dùng `ngrok` hoặc `localtunnel` để mở port public tạm thời cho Java backend gọi tới.

## 4. Cơ Sở Dữ Liệu Chuyên Biệt (Vector & Graph Database)
*   **Vector Database:** **`Qdrant`** (Mã nguồn mở, chạy bằng Docker).
    *   **Lý do chọn:** Lưu trữ 1000+ câu hỏi chuyên môn và các best practices, kết nối cực kỳ mượt mà với `Spring AI`.
*   **Graph Database:** **`Neo4j`** (Chạy qua Docker).
    *   **Lý do chọn:** Xây dựng Đồ thị tri thức (Knowledge Graph). Cùng với Qdrant, Neo4j tạo ra cơ chế **Hybrid Search** mạnh mẽ.
