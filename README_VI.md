# SmartAOI

[English](README.md)

SmartAOI là nguyên mẫu ứng dụng desktop cho trạm kiểm tra quang học tự động (AOI) dành cho bo mạch in và quy trình lắp ráp bề mặt. Dự án minh họa cách truy xuất một kết luận chất lượng từ ảnh đầu vào, qua phép kiểm tra và kết quả của trạm, đến bản ghi cơ sở dữ liệu và quyết định xét duyệt của người vận hành.

Demo mặc định dùng **camera, băng tải và PLC Modbus TCP mô phỏng** với ảnh PCB công khai và các biến thể ảnh bo tốt tổng hợp. Giao diện PySide6 và CLI dùng cùng dịch vụ kiểm tra và lưu kết quả.

![Trang kiểm tra trực tiếp SmartAOI hiển thị một sản phẩm DeepPCB mô phỏng với hộp lỗi](assets/screenshots/02_live_vi.png)

## Chạy nhanh

Trên Linux với Bash và Python 3.11 hoặc 3.12, dùng bản PyTorch CPU cho demo hoặc bỏ `--cpu-only` để dùng bản do nguồn gói mặc định cung cấp.

```bash
git clone https://github.com/hana200804/SmartAOI.git
cd SmartAOI
bash scripts/setup.sh --cpu-only
.venv/bin/python -m app.cli demo --line deeppcb --units 5
.venv/bin/python -m app.gui.main --lang vi
```

Script tạo `.venv`, cài thư viện GUI, ML, OCR và công cụ kiểm thử, tải DeepPCB cùng các nhóm PCB của VisA, tạo dữ liệu demo và chạy test. Thêm `--skip-visa` nếu chỉ chạy DeepPCB hoặc `--fit-patchcore` để tạo model cho demo VisA. Trong giao diện, mở **Kiểm tra trực tiếp**, chọn **DeepPCB · PCB trần** và bấm **Bắt đầu**. [Cài đặt và xác minh clone sạch](docs/INSTALL.md) · [Hướng dẫn vận hành](docs/USER_GUIDE.md)

## Trạng thái và kết quả đã đo

| Chức năng | Bằng chứng và phạm vi |
| --- | --- |
| Trạm mô phỏng và quy trình vận hành | CLI và GUI dùng camera, băng tải và PLC mô phỏng. Bản ghi kiểm tra có cờ mô phỏng. HMI hiển thị kết luận, bằng chứng, lịch sử theo sê-ri, nhận xét xét duyệt và chức năng xuất báo cáo. [Lần chạy trên clone sạch](docs/INSTALL.md#xác-minh-trên-clone-sạch) |
| Kiểm tra bằng ảnh mẫu | Trên tập test DeepPCB với ORB, F1 hộp bỏ qua loại lỗi đạt **92,80%** khi chấm theo quy ước hộp nhãn và **6,21%** khi chấm hộp dự đoán sát lỗi. Bài thử bo tốt tổng hợp loại **3 trên 100** ảnh. Khóa JSON `test.orb.convention_matched.class_agnostic.f1`, `test.orb.strict.class_agnostic.f1` và `synthetic_good_false_rejects`. [JSON](evaluation/reports/golden_deeppcb.json) · [Giao thức đánh giá](docs/reports/GOLDEN_EVAL.md) |
| Phát hiện bất thường | PatchCore với ResNet-18 đạt **AUROC mức ảnh 0,9309** trên tập test VisA PCB1. Báo cáo cũng đánh giá PaDiM và phương pháp cổ điển. Khóa `results[0].image_auroc` trong JSON bất thường. [JSON](evaluation/reports/anomaly_visa.json) · [So sánh](docs/reports/CLASSICAL_VS_DL.md) |
| YOLO và ONNX | Huấn luyện đầy đủ 120 epoch trên GPU T4 của Kaggle (YOLO11n, YOLOv8n, YOLO11s; hai giao thức `official` và `group_holdout`). YOLO11n `official` (ONNX) đạt **mAP@50 0,9674** trên tập test DeepPCB, nhưng ở ngưỡng 0,25 loại oan **30,0%** mẫu tốt. Với ngưỡng chọn trên validation (0,80), loại oan giảm còn **4,0%** và **2/500** ảnh lỗi bị lọt, đổi lại recall theo hộp giảm còn **0,7666**. Khóa JSON `onnx_inspector.ap.map50`, `onnx_inspector.negative_templates.false_reject_rate`, `test.chosen`. [JSON đánh giá](evaluation/reports/detection_deeppcb_yolo11n_official.json) · [JSON quét ngưỡng](evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json) · [Báo cáo](docs/reports/DETECTION_EVAL.md) |
| Độ trễ bộ phát hiện | YOLO11n `official` ở 640 px trên laptop phát triển (i5-11400H, RTX 3050 Laptop): P95 tổng **74,27 ms** với ONNX Runtime CPU FP32 (đường inspector đang dùng) và **13,94 ms** với PyTorch CUDA FP32. Khóa JSON `results[*].latency_ms.total.p95` theo `backend` và `imgsz`. [JSON](benchmarks/reports/detector_benchmark_yolo11n_official.json) · [Báo cáo](docs/reports/DETECTION_EVAL.md) |
| OCR và truy xuất sê-ri | Trên nhãn tổng hợp, tỷ lệ khớp chính xác là **80,31%** với QR, **57,50%** với EAN-13 và **89,56%** với sê-ri OCR. Hiệu năng trên nhãn PCB thật và ký tự khắc laser chưa được đo. Khóa JSON `overall.qr.exact_match_rate`, `overall.barcode.exact_match_rate` và `overall.ocr.exact_match_rate`. [JSON](evaluation/reports/ocr_synthetic.json) · [Hướng dẫn OCR](docs/OCR.md) |
| Tích hợp sản xuất | Xác nhận trên dây chuyền vật lý, camera GenICam, MES/OPC UA và kiểm chứng triển khai PostgreSQL vẫn ở lộ trình. [Lộ trình](ROADMAP.md) |

## Luồng xử lý

```mermaid
flowchart LR
    PLC["PLC Modbus TCP mô phỏng"] -->|Kích hoạt và mã sản phẩm| Station["Bộ điều khiển trạm"]
    Station -->|Lấy ảnh| Camera["Adapter camera (dataset trong demo)"]
    Camera --> Pipeline["Pipeline kiểm tra"]
    Recipe["Công thức sản phẩm và vùng kiểm tra"] --> Pipeline
    Pipeline --> Inspectors["Ảnh mẫu, YOLO, phát hiện bất thường, OCR"]
    Inspectors --> Decision["Bộ kết luận PASS / FAIL / REVIEW"]
    Decision --> Store["SQLite và tệp ảnh: kết quả, nhật ký, xét duyệt"]
    Store --> HMI["Giao diện PySide6 và xuất báo cáo"]
    Store -->|Kết quả đã ghi| Station
    Station -->|Kết quả và xác nhận| PLC
```

Bộ kiểm tra đang bật có thể trả bằng chứng hoặc lỗi hệ thống. Bộ kết luận chuyển lỗi hệ thống sang `REVIEW` hoặc `FAIL` tùy công thức. `REVIEW` giữ sản phẩm để người vận hành đánh giá. Lịch sử lưu kết luận tự động và xét duyệt của người vận hành thành các bản ghi riêng. [Kiến trúc](docs/ARCHITECTURE.md) · [Giao tiếp PLC](docs/PLC_INTERFACE.md)

![Trang lịch sử SmartAOI với bộ lọc, ảnh kiểm tra và nút truy xuất sê-ri](assets/screenshots/04_history_vi.png)

## Dữ liệu và giấy phép

| Tài nguyên | Phạm vi và điều khoản |
| --- | --- |
| DeepPCB | Cặp ảnh mẫu và ảnh kiểm tra bo trần. Kho dữ liệu có giấy phép MIT và README gốc ghi mục đích nghiên cứu. Tác giả chèn nhiều lỗi bằng phương pháp nhân tạo. [DeepPCB](https://github.com/tangsanli5201/DeepPCB) |
| VisA | Các nhóm PCB cung cấp ảnh và mặt nạ để đánh giá phát hiện bất thường trên bo đã lắp ráp. Giấy phép dữ liệu là CC BY 4.0. [VisA trên AWS Open Data](https://registry.opendata.aws/visa/) |
| SolDef_AI | Dữ liệu khuyết tật mối hàn được tham chiếu trong quy trình huấn luyện. Cần đối chiếu điều khoản của bản dữ liệu được phân phối. [Ghi chú dữ liệu và giấy phép](docs/DATASETS_AND_LICENSES.md) |
| Mã nguồn và model | Metadata của gói SmartAOI khai báo MIT. Thư viện và model bên thứ ba có điều khoản riêng, gồm AGPL-3.0 hoặc giấy phép thương mại cho Ultralytics, Apache-2.0 cho model PaddleOCR đi kèm RapidOCR và LGPL cho PySide6. [Danh mục giấy phép](docs/DATASETS_AND_LICENSES.md) |

Dataset, trọng số sinh ra và dữ liệu chạy tại máy được lưu ngoài Git.

## Cấu trúc dự án

| Đường dẫn | Vai trò |
| --- | --- |
| `app/` | CLI, giao diện Qt và dịch vụ nối khâu lấy ảnh, kiểm tra và lưu kết quả |
| `core/`, `configs/` | Pipeline, quy tắc quyết định, công thức sản phẩm và cấu hình trạm |
| `vision/` | Căn chỉnh, ảnh mẫu, YOLO, phát hiện bất thường và OCR |
| `industrial/` | Adapter camera, điều khiển trạm Modbus và mô phỏng |
| `database/` | Lịch sử kiểm tra, nhật ký thay đổi, KPI và xuất CSV/Excel |
| `evaluation/`, `benchmarks/`, `training/` | Đánh giá tái lập, báo cáo benchmark và quy trình huấn luyện |
| `scripts/`, `tests/`, `docs/` | Cài đặt, chuẩn bị dữ liệu, bộ kiểm thử và tài liệu |

## Kiểm thử và lộ trình

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -m gui
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Test cần dữ liệu hoặc trọng số cục bộ sẽ báo bỏ qua khi thiếu đầu vào. Các mốc tiếp theo là huấn luyện bộ phát hiện đầy đủ, đánh giá trên tập giữ riêng, rồi kiểm chứng với quang học, chiếu sáng và mẫu sản xuất thật. [Bằng chứng cài đặt](docs/INSTALL.md#xác-minh-trên-clone-sạch) · [Lộ trình](ROADMAP.md)

SmartAOI là nguyên mẫu nghiên cứu và portfolio, chưa được chứng nhận để nghiệm thu sản phẩm hoặc đảm bảo an toàn máy. Lượt mô phỏng có nhãn trong giao diện, log và bản ghi kiểm tra. Dự án không đưa ra tuyên bố về quy trình sản xuất thực tế của bất kỳ công ty nào.
