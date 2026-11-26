# CHANGELOG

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
