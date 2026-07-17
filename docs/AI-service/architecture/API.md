# Tài Liệu API & Giao Tiếp (gRPC Contracts)

Là một service thuần logic, AI Service không mở bất kỳ cổng HTTP REST nào ra thế giới bên ngoài (Ngoại trừ cổng Health Check `:8003`).

Mọi giao tiếp đều phải thông qua **gRPC** tại port `:8103`, và người gọi duy nhất là **Interview Service**.

---

## 1. Giao Tiếp Hai Chiều (Bidirectional Streaming gRPC)

Đây là hợp đồng (Contract) xương sống cho tính năng Chatbox thời gian thực.
Sử dụng Spring gRPC để xử lý luồng stream.

```protobuf
syntax = "proto3";
package com.mydream.aiservice.grpc;

service AiChatService {
    // 1 ống kết nối (stream) duy nhất xuyên suốt buổi phỏng vấn
    rpc ChatStream (stream ChatRequest) returns (stream ChatResponse);
}

message ChatRequest {
    string session_id = 1;
    string user_message = 2; // Câu trả lời của ứng viên
    string current_question = 3; // Câu hỏi ứng viên đang trả lời
    int32 question_index = 4;
}

message ChatResponse {
    int32 score = 1;         // Điểm đánh giá (0-10)
    string feedback = 2;     // Lời nhận xét của AI
    string next_question = 3;// Câu hỏi tiếp theo AI sinh ra
    bool is_completed = 4;   // Đánh dấu kết thúc buổi phỏng vấn
}
```

### Tại sao lại chọn Bidirectional?
*   AI Service nhận lệnh (Request) liên tục từ Interview.
*   Nó gửi Response về ngay lập tức mỗi khi Gemini trả kết quả, không cần đợi ngắt kết nối.
*   Cực kỳ phù hợp nếu tương lai muốn hiển thị chữ "AI đang gõ..." (Typing effect) cho người dùng.

---

## 2. Giao Tiếp Một Chiều (Unary gRPC)

Dành cho các tác vụ nặng, một lần (One-off Tasks) như đọc ảnh JD hay sinh bộ câu hỏi tĩnh.

```protobuf
service AiVisionService {
    rpc ExtractJd (JdRequest) returns (JdResponse);
}

message JdRequest {
    bytes image_data = 1; // File ảnh nén nhị phân
}

message JdResponse {
    string job_title = 1;
    string level = 2;
    repeated string required_skills = 3;
}
```

*   **Đặc điểm:** Tác vụ này gọi Gemini 1.5 Pro, thời gian chờ có thể lên tới 2-5 giây. Dùng Unary là hoàn toàn phù hợp vì người dùng lúc đăng JD sẵn sàng chờ màn hình Loading vài giây.
