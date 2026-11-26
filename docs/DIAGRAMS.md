# Sơ đồ SmartAOI

Các sơ đồ đầu mô tả nguyên mẫu hiện tại. Sơ đồ triển khai ở cuối minh họa kiến trúc đề xuất cho trạm thử. Xem [kiến trúc](ARCHITECTURE.md), [bản đồ thanh ghi](PLC_INTERFACE.md) và [kế hoạch triển khai](DEPLOYMENT.md).

## Kiến trúc phần mềm

```mermaid
flowchart LR
    HMI["HMI PySide6"] --> Bridge["QtBridge"]
    CLI["CLI"] --> Context["AppContext"]
    Bridge --> Context
    Context --> Service["InspectionService"]
    Context --> Runner["LineRunner"]
    Source["CameraSource"] --> Runner
    PLC["Modbus PLC hoặc PLC mô phỏng"] <--> Station["StationController và PlcClient"]
    Station -->|"Yêu cầu kiểm tra"| Runner
    Runner -->|"Frame và InspectionContext"| Service
    Service --> Pipeline["InspectionPipeline"]
    Pipeline --> Inspectors["Inspector bật trong recipe"]
    Inspectors --> Decision["DecisionEngine"]
    Decision --> Pipeline
    Pipeline --> Repo["Repository và kho ảnh"]
    Repo --> DB[("DB và tệp ảnh")]
    Pipeline -->|"InspectionResult"| Service
    Service -->|"Verdict và ảnh"| Bridge
    Service -->|"Kết quả của sản phẩm"| Runner
    Runner -->|"StationResult"| Station
```

## Xử lý ảnh và quyết định

```mermaid
flowchart TB
    Capture["Ảnh và ngữ cảnh từ camera"] --> Validate{"Ảnh hợp lệ?"}
    Validate -->|"Có"| Inspect["Chạy bộ kiểm tra bật trong recipe"]
    Validate -->|"Không hoặc lỗi thu ảnh"| Fault["Kết quả lỗi hệ thống"]
    Inspect --> Golden["Golden · căn chỉnh, so với mẫu theo FOV và ROI"]
    Inspect --> Anomaly["Anomaly · PatchCore hoặc PaDiM"]
    Inspect --> Detector["Detector · YOLO ONNX"]
    Inspect --> OCR["OCR · vùng cấu hình, ký tự và mã được hỗ trợ"]
    Golden --> Decision["Decision Engine · lỗi hệ thống, quy tắc ROI và ngưỡng"]
    Anomaly --> Decision
    Detector --> Decision
    OCR --> Decision
    Fault --> Decision
    Decision --> Result["PASS, FAIL hoặc REVIEW"]
    Result --> Persist["Lưu bản ghi và ảnh theo cấu hình"]
    Persist -->|"Lưu thành công"| Deliver["Phát kết quả cho ứng dụng"]
    Persist -->|"Lỗi lưu"| Review["Ghi nhận lỗi, đổi PASS thành REVIEW"]
```

## Bắt tay PLC

```mermaid
sequenceDiagram
    participant P as PLC Modbus server
    participant S as Station Modbus client
    participant I as Dịch vụ kiểm tra
    Note over P,S: Hai bên cập nhật heartbeat theo nhịp cấu hình
    P->>P: Ghi PART_ID và bật PLC_TRIGGER
    S->>P: Đọc trigger, mode và PART_ID
    S->>P: Ghi VIS_STATUS = BUSY
    S->>I: Thu ảnh và yêu cầu kiểm tra
    alt Có kết quả trong lượt đang hoạt động
        I-->>S: Verdict, mã lỗi và thời gian
        S->>P: Ghi VIS_RESULT, VIS_ERROR_CODE, VIS_INSPECT_MS và ACK_PART_ID
        S->>P: Ghi VIS_STATUS = READY + COMPLETE
        P->>P: Đối chiếu ID, đọc verdict và phân luồng chất lượng
        P->>P: Hạ trigger và bật PLC_RESULT_ACK
        S->>P: Đọc ACK khớp lượt, xóa COMPLETE và VIS_RESULT
        S-->>S: Phát sự kiện ACK cho timeline HMI
        P->>P: Hạ PLC_RESULT_ACK
    else Hết hạn kiểm tra
        P->>P: Đặt alarm, loại bo và kết thúc lượt
        S->>P: Xóa trạng thái cũ khi nhận kết thúc lượt
        Note over S,I: Kết quả đến muộn không cấp PASS cho lượt đã hết hạn
    end
```

Simulator dùng ACK để kết thúc lượt timeout. Timeline chỉ ghi ACK cho kết quả đã công bố, còn COMPLETE và khớp ID khi station đọc thanh ghi. Việc xác nhận vị trí vật lý của sản phẩm thuộc về hệ thống bên ngoài.

## Trạng thái station

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> READY: Kết nối và đọc được trạng thái
    IDLE --> BUSY: Có trigger hợp lệ ngay lượt đầu
    READY --> BUSY: AUTO và trigger mới
    BUSY --> READY: Ghi kết quả hoặc kết thúc lượt
    READY --> READY: Xử lý xung lặp hợp lệ trong cùng phiên
    state "PLC_LOST" as Lost
    state "DISCONNECTED" as Down
    READY --> Lost: Heartbeat đứng
    BUSY --> Lost: Heartbeat đứng
    IDLE --> Down: Lỗi kết nối
    READY --> Down: Lỗi truyền thông
    BUSY --> Down: Lỗi truyền thông
    Lost --> Down: Lỗi truyền thông
    Lost --> READY: Heartbeat đổi và trạm rảnh
    Lost --> BUSY: Heartbeat đổi trong lúc có việc
    Down --> READY: Kết nối lại và trạm rảnh
    Down --> BUSY: Kết nối lại và có việc
    IDLE --> STOPPED: Dừng
    READY --> STOPPED: Dừng
    BUSY --> STOPPED: Dừng
    Lost --> STOPPED: Dừng
    Down --> STOPPED: Dừng
    STOPPED --> READY: Khởi động lại và trạm rảnh
    STOPPED --> BUSY: Khởi động lại và có trigger
    STOPPED --> Down: Khởi động lại gặp lỗi kết nối
```

Trạng thái nội bộ READY có thể cùng tồn tại với bit COMPLETE trong thanh ghi. Mất heartbeat hoặc phiên TCP làm hủy dữ liệu chống trùng của phiên trước. ID sản phẩm vừa quan sát chỉ được dùng lại trong phiên liên tục.

## Mô hình dữ liệu

```mermaid
erDiagram
    INSPECTIONS ||--o{ DEFECTS : "chứa"
    INSPECTIONS ||--o{ OPERATOR_REVIEWS : "được duyệt"
    INSPECTIONS {
        int id PK
        string inspection_id UK
        string product_code
        string serial_number
        bigint part_id
        datetime started_at
        string verdict
        int error_code
        string recipe_name
        string recipe_version
        string config_hash
        json model_versions
        text image_path
        text result_image_path
        boolean simulated
    }
    DEFECTS {
        int id PK
        int inspection_id FK
        string defect_type
        float confidence
        int x
        int y
        int w
        int h
        string source
        string roi_name
    }
    OPERATOR_REVIEWS {
        int id PK
        int inspection_id FK
        datetime ts
        string operator
        string final_verdict
        string comment
    }
    SYSTEM_EVENTS {
        int id PK
        datetime ts
        string component
        string level
        string code
        text message
    }
    AUDIT_LOG {
        int id PK
        datetime ts
        string actor
        string action
        string entity
        string entity_id
        json details
    }
    SCHEMA_VERSION {
        int id PK
        int version
    }
```

Các trường ảnh là đường dẫn tệp. Recipe nằm trong YAML. Audit và system events có vòng đời riêng. Sơ đồ chọn các trường phục vụ truy xuất, xem [mô hình DB](DATABASE.md) để biết kiểu và trường bổ sung.

## Topology triển khai đề xuất

```mermaid
flowchart LR
    subgraph Cell["Vùng OT của trạm thử"]
        Encoder["Cảm biến hoặc encoder"] --> QualityPLC["PLC chất lượng và điều khiển chu kỳ"]
        QualityPLC -->|"Trigger phần cứng theo thiết kế trạm"| Camera["Camera công nghiệp và đèn"]
        Camera -->|"Ảnh"| IPC["IPC SmartAOI"]
        QualityPLC <-->|"Modbus TCP · tín hiệu chất lượng"| IPC
        IPC --> Images[("Kho ảnh và artifact")]
        IPC --> DB[("DB cục bộ hoặc PostgreSQL vùng OT")]
    end
    subgraph Safety["Mạch an toàn độc lập"]
        EStop["E-stop, rèm quang và che chắn"] --> SafetyPLC["Safety PLC hoặc relay an toàn"]
        SafetyPLC --> Actuator["Cơ cấu đưa máy về trạng thái an toàn"]
    end
    IPC -.->|"Kết quả đã lưu cần xuất bản"| Gateway["Gateway vùng đệm · đề xuất OPC UA"]
    Gateway -.->|"Luồng đã kiểm soát"| MES["MES vùng IT"]
```
