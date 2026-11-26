# CHANGELOG

## [0.3.0] - 2026-11-26

### Thêm mới
- Backend PyTorch CUDA cho `DetectorInspector` (`detector_backend: cuda`), tự quay về ONNX CPU có cảnh báo khi không có CUDA.
- Ngưỡng xác nhận theo nguồn lỗi (`per_source_fail_confidence`) trong `DecisionRules`; recipe `deeppcb_golden_yolo`; đánh giá `evaluation/decision_line_deeppcb.py`.
- Kiểm tra cấu trúc sau căn chỉnh golden (`vision/alignment/validation.py`), cache đặc trưng golden theo FOV, ECC thu nhỏ.
- Fusion golden + PatchCore (`vision/anomaly/fusion.py`), recipe `visa_pcb2_fusion_demo`, nghiên cứu `evaluation/anomaly_escape_study.py`.
- Vòng học chủ động: `training/active_learning/` (export ảnh REVIEW → YOLO/LabelMe, merge nhãn đã duyệt vào train).

### Thay đổi
- Recipe `deeppcb_demo` giữ golden-only vì YOLO không giảm lọt lỗi trên DeepPCB mà tăng loại oan.

## [0.2.0] - 2026-11-26

### Thêm mới
- Huấn luyện đầy đủ 120 epoch trên Kaggle T4: YOLO11n, YOLOv8n, YOLO11s × giao thức `official`/`group_holdout`, và YOLO11n trên SolDef_AI (mối hàn SMT). Kernel `training/kaggle/kaggle_train.py`.
- `evaluation/detection_threshold_sweep.py`: chọn ngưỡng vận hành trên validation, chấm test một lần.
- Benchmark độ trễ YOLO11n trên máy phát triển.

### Sửa lỗi
- Kernel Kaggle chỉ nhận mã nguồn từ dataset đã ghim (security review); chấp nhận bản zip đã được Kaggle giải nén.

## [0.1.0] - 2026-11-26

### Thêm mới
- Hợp đồng interface, pipeline kiểm tra, InspectionService đa luồng, AppContext, LineRunner, CLI (`demo`, `inspect`, `batch`, `report`, `gui`).
- Golden sample (ORB/AKAZE/ECC/phase registration, dải dung sai mép, SSIM, morphology, contour, ROI) + đánh giá DeepPCB.
- PatchCore / PaDiM tự cài đặt, đánh giá VisA PCB1–4, hiệu chỉnh ngưỡng vận hành cấp dây chuyền.
- YOLO: chuẩn bị DeepPCB (chia theo nhóm, kiểm tra trùng), wrapper huấn luyện, notebook Colab, inspector ONNX có tiling, benchmark.
- OCR: QR, EAN-13, serial (RapidOCR), truy xuất theo serial.
- Decision Engine PASS/FAIL/REVIEW với fail-safe; recipe có version + lịch sử + audit.
- SQLite (sẵn sàng PostgreSQL), KPI, FPY, Pareto, xu hướng theo giờ địa phương, xuất CSV/Excel.
- Camera adapters (file, folder, video, webcam, RTSP, mô phỏng, khung GenICam), FrameGrabber, PLC simulator Modbus TCP, StationController.
- GUI PySide6 11 màn hình (VI/EN, tối/sáng).
- Soak test, benchmark độ trễ đầu-cuối, script kiểm toán số liệu tài liệu.
- Tài liệu: kiến trúc, nghiệp vụ SMT, triển khai, sơ đồ, hạn chế, cài đặt, hướng dẫn vận hành, giải thích dự án, câu hỏi phỏng vấn, CV, kịch bản video.

### Sửa lỗi
Xem `PROGRESS.md` §"Lỗi tìm ra khi review" (11 mục, mỗi mục có test).
