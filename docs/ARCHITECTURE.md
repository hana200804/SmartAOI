# Kiến trúc SmartAOI

## 1. Bối cảnh: trạm AOI nằm ở đâu trên dây chuyền SMT

```
PCB trần → In kem hàn → SPI → Pick & Place → Lò Reflow → AOI (sau reflow) → ICT → FATP → Đóng gói
                         ▲                                  ▲
               (đo thể tích/chiều cao kem)        SmartAOI mô phỏng trạm này
```

SmartAOI kiểm tra ảnh bo mạch (PCB trần: DeepPCB; bo đã gắn linh kiện: VisA PCB1–4, SolDef_AI)
và trả về PASS / FAIL / REVIEW cho từng sản phẩm, giống cách một trạm AOI chuyển bo lỗi sang
trạm sửa/xác nhận (repair/verify) và báo lên MES. Đây là **nguyên mẫu**: dây chuyền, PLC và camera
đều là mô phỏng, trừ khi người dùng cấu hình phần cứng thật một cách tường minh.

## 2. Thiết kế phân lớp (ports & adapters)

```
┌───────────────────────── app/ ─────────────────────────┐
│ gui/ (HMI PySide6)   services/ (dịch vụ không phụ thuộc Qt) │
└──────────────┬─────────────────────────────────────────┘
               │ gọi
┌──────────────▼──────────── core/ ──────────────────────┐
│ inspection_pipeline  decision_engine  recipe_manager    │
│ models (hợp đồng dữ liệu)  interfaces (cổng Inspector)  │
└──────┬───────────────────────┬─────────────────┬────────┘
       │ cổng Inspector         │ cổng CameraSource│ repository
┌──────▼──────── vision/ ┐ ┌────▼── industrial/ ─┐ ┌▼─ database/ ─┐
│ preprocessing alignment│ │ camera/ (adapter)    │ │ SQLAlchemy    │
│ golden detection       │ │ plc/ (Modbus client, │ │ SQLite → PG   │
│ anomaly ocr            │ │  station controller) │ │ nhật ký thay đổi│
└────────────────────────┘ │ simulator/ (PLC+băng tải)│ └───────────────┘
                           └──────────────────────┘
```

Quy tắc: `core/` không import GUI, torch hay pymodbus. Phần cứng nằm sau interface `CameraSource`
và bảng thanh ghi Modbus. Thiết bị thật là adapter riêng, mặc định bị tắt.

## 3. Luồng kiểm tra một sản phẩm

```
PLC TRIGGER(part_id) ─► StationController ─► chống trùng(part_id) ─► BUSY
   ─► CameraSource.grab(timeout) ──(lỗi)──► defect loại SYSTEM ─┐
   ─► InspectionPipeline:                                        │
        kiểm tra ảnh (rỗng/hỏng/sai kích thước)                  │
        căn chỉnh về ảnh mẫu (ORB/AKAZE + RANSAC homography, ECC)│
        chạy các Inspector bật trong recipe (golden/YOLO/anomaly/OCR)
   ─► DecisionEngine(outputs, recipe.rules) ◄────────────────────┘
        → PASS / FAIL / REVIEW + lý do (+ error_code)
   ─► Repository.save(kết quả, ảnh)  (lỗi DB ⇒ REVIEW + cảnh báo, không bao giờ PASS âm thầm)
   ─► PLC: RESULT, ACK_PART_ID, COMPLETE  ◄── PLC RESULT_ACK ─► READY
```

## 4. Ngữ nghĩa Decision Engine

| Điều kiện | Kết quả |
|-----------|---------|
| Có inspector `ok=False` (lỗi camera/model/căn chỉnh/IO) | `rules.on_system_error` (mặc định REVIEW, không bao giờ PASS) |
| Điểm số không hợp lệ: anomaly score hoặc confidence là NaN/±inf, confidence ngoài [0,1], anomaly score < 0 (`INVALID_SCORE`) | `rules.on_system_error` — phát hiện khi review: trước đó NaN lọt thành PASS |
| Thiếu inspector bắt buộc | `rules.on_missing_inspector` |
| Lỗi thuộc loại nghiêm trọng hoặc nằm trong ROI nghiêm trọng, conf ≥ `fail_confidence` | FAIL |
| Một lỗi có diện tích > `max_defect_area_px` | FAIL |
| Số lỗi xác nhận > `max_defect_count` (hoặc `max_count` theo loại) | FAIL |
| Anomaly score ≥ `anomaly_fail_threshold` | FAIL |
| Có lỗi với `ignore_below ≤ conf < fail_confidence`, hoặc anomaly score trong vùng review | REVIEW |
| Bắt buộc đọc serial nhưng không đọc được | REVIEW |
| Còn lại | PASS |

## 5. Nhật ký quyết định kỹ thuật (ADR)

| # | Quyết định | Lý do | Phương án đã loại |
|---|-----------|-------|-------------------|
| D1 | Python 3.12 + venv bằng `uv` | wheel torch/ultralytics đã có trong cache uv (hardlink → gần như không tốn thêm đĩa khi chỉ còn 7 GB) | conda (tốn đĩa), Python 3.10 hệ thống (cũ) |
| D2 | PySide6-Essentials + pyqtgraph cho GUI/biểu đồ | HMI desktop gốc, giấy phép LGPL, vẽ nhanh; bản Essentials tránh ~300 MB Addons (QtCharts) | Electron/web (nặng), Tkinter (yếu cho HMI) |
| D3 | Tự cài đặt PatchCore/PaDiM trên backbone torchvision | gọn, minh bạch (giải thích được khi phỏng vấn), không kéo theo Lightning | Anomalib (nhiều phụ thuộc, hay đổi API) — dùng làm tham khảo |
| D4 | RapidOCR (model PaddleOCR chạy qua ONNX Runtime) + QR/barcode của OpenCV | cùng họ model với PaddleOCR nhưng không cần PaddlePaddle (~1 GB+) | PaddleOCR (đĩa), Tesseract (cần sudo apt) |
| D5 | Modbus TCP: PLC là server, PC vision là client; simulator là pymodbus server | mô hình AOI↔PLC phổ biến nhất; simulator và PLC thật dùng chung code client | OPC UA (dự kiến cho phía MES), TCP thô |
| D6 | SQLite qua SQLAlchemy 2 | DB cục bộ không cần quản trị; cùng model chạy được PostgreSQL chỉ bằng đổi URL | sqlite3 thuần (khó nâng cấp) |
| D7 | Ultralytics YOLO để phát hiện có giám sát, ONNX Runtime để triển khai | công cụ huấn luyện trưởng thành, export ONNX dễ; ORT bỏ được torch khỏi runtime | MMDetection (nặng), Detectron2 |
| D8 | Huấn luyện đầy đủ trên Colab, GPU máy chỉ chạy thử ngắn | theo yêu cầu người dùng; VRAM 4 GB + 7 GB đĩa | huấn luyện đầy đủ trên máy |
| D9 | Mặc định `on_system_error = REVIEW` | bo được đưa đi kiểm tra thủ công thay vì xuất xưởng; có thể đổi thành FAIL | PASS (bị cấm) |

Lưu ý giấy phép: Ultralytics dùng **AGPL-3.0**. Với repo portfolio công khai thì không sao; triển khai
thương mại mã nguồn đóng cần giấy phép Ultralytics Enterprise hoặc detector có giấy phép thoáng hơn.
