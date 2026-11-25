# Dataset, model và giấy phép

Mỗi worker thêm một mục cho tài nguyên mình đưa vào. Dataset không được commit vào git; dùng script trong `scripts/` để tải lại.

## DeepPCB
- Nguồn: https://github.com/tangsanli5201/DeepPCB — bài báo: Tang et al., "Online PCB Defect Detector On A New PCB Defect Dataset", arXiv:1902.06197
- Giấy phép: MIT (file LICENSE trong repo). README gốc ghi "dùng cho mục đích nghiên cứu".
- Nội dung: 1.500 cặp ảnh (ảnh mẫu `_temp` + ảnh kiểm tra `_test`), 640×640, nhị phân hóa, ~48 px/mm, 6 lớp: open, short, mousebite, spur, copper (spurious copper), pin-hole.
- Hạn chế: phần lớn lỗi được tác giả **thêm nhân tạo**; ảnh đã căn chỉnh sẵn và nhị phân hóa → dễ hơn ảnh dây chuyền thật.
- Tải: `datasets/raw/deeppcb` (zip từ codeload.github.com).

## Thư viện chính
| Thư viện | Giấy phép | Ghi chú |
|---|---|---|
| OpenCV | Apache-2.0 | |
| PyTorch / torchvision | BSD-3 | |
| Ultralytics YOLO | **AGPL-3.0** | thương mại đóng cần Enterprise license |
| ONNX Runtime | MIT | |
| PySide6 | LGPL-3.0 | |
| pyqtgraph | MIT | |
| pymodbus | BSD-3 | |
| SQLAlchemy | MIT | |
| RapidOCR | Apache-2.0 | model PaddleOCR (Apache-2.0) |
