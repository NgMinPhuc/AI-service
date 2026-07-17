# Kiến Trúc Phân Tầng (Layered Architecture) - MyDream

Sơ đồ dưới đây được thiết kế theo tư duy **Phân Tầng (Layered)** và **Cô Lập Cơ Sở Dữ Liệu (Database-per-service)**. Cách trình bày này đơn giản, trực quan và thể hiện rõ rệt công nghệ bên trong từng Core Service.

```mermaid
flowchart TB
    %% --- ĐỊNH DẠNG MÀU SẮC ---
    classDef app fill:#e1f5fe,stroke:#0277bd,stroke-width:2px,color:#000;
    classDef db fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#000;
    classDef broker fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#000;

    %% LAYER 1
    FE["Angular Web / Mobile App"]:::app

    %% LAYER 2
    GATEWAY["Traefik v3 (Edge Router)<hr>Go BFF (Auth Middleware & Transcoder)"]:::app

    FE -- "HTTPS REST & WebSocket" --> GATEWAY

    %% LAYER 3
    ID["1. Identity Service<hr>Java 17<br>Spring Boot<br>gRPC Server"]:::app
    INT["2. Interview Service<hr>Java 17<br>Spring Boot<br>Outbox Pattern"]:::app
    AI["3. AI Service<hr>Java 17<br>Spring AI<br>Gemini LLM"]:::app
    NOTI["4. Notification Service<hr>Go 1.23<br>Fiber v3<br>Event-Driven"]:::app

    %% ĐIỀU HƯỚNG TỪ GATEWAY (TỎA XUỐNG 4 NHÁNH NGANG HÀNG)
    GATEWAY ==>|"gRPC :8101"| ID
    GATEWAY ==>|"gRPC :8102"| INT
    GATEWAY ==>|"gRPC :8103"| AI
    GATEWAY ==>|"WS Upgrade"| NOTI

    %% DATABASES TƯƠNG ỨNG MỖI SERVICE
    ID_DB[("PostgreSQL<br>Redis")]:::db
    ID -...- ID_DB

    INT_DB[("PostgreSQL<br>MongoDB<br>Redis")]:::db
    INT -...- INT_DB

    AI_DB[("PostgreSQL<br>MongoDB<br>Qdrant<br>Neo4j<br>MinIO<br>Redis")]:::db
    AI -...- AI_DB

    NOTI_DB[("MongoDB<br>Redis Pub/Sub")]:::db
    NOTI -...- NOTI_DB

    %% KẾT NỐI NỘI BỘ
    INT <-->|"Bidirectional gRPC"| AI

    %% EVENT BROKER
    Kafka{"Apache Kafka<br>(Event Broker)"}:::broker

    %% Kéo dài mũi tên (-...->) để đẩy Kafka xuống xa hơn
    ID -...->|"Publish"| Kafka
    INT -...->|"Publish"| Kafka
    GATEWAY -...->|"Subscribe"| Kafka
    NOTI -...->|"Subscribe"| Kafka
```

## Giải Thích Bố Cục Mới (Simpler & Smarter)

1. **Top-Down & Trái-Sang-Phải (Phân Tầng Tuyệt Đối):** Dòng chảy dữ liệu đi từ trên xuống dưới (FE -> Gateway -> Core Service). Rất dễ để giải thích khi bảo vệ đồ án.
2. **Cô lập Database (Database-per-service):** Ở Layer 3, mỗi service được bao bọc trong một ranh giới (Domain) riêng, tách biệt hoàn toàn với các service khác. Database của ai thì người nấy giữ. Điều này thể hiện tính Độc Lập chuẩn mực của kiến trúc Microservices.
3. **Danh sách Công nghệ rõ ràng:** Thay vì phải đọc tài liệu, người xem sơ đồ có thể nhìn ngay vào hộp của `AI Service` và thấy "À, thằng này code bằng Java 17, xài Spring AI và dùng Gemini". Rất trực quan và có sức chứa thông tin cao.
4. **Mũi tên (Arrows):** 
   * Mũi tên nét đậm (==>) dùng cho Request từ Gateway.
   * Mũi tên nét đứt (-.-) dùng cho truy xuất Database và bắn/nhận Event Kafka để giảm sự rối rắm cho tổng thể bức hình.
