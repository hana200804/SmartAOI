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

## VisA

- Amazon Science, Zou và cộng sự, *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*. Giấy phép dữ liệu CC BY 4.0 được công bố trong README chính thức và AWS Open Data. [README của Amazon](https://github.com/amazon-science/spot-diff#license) · [AWS Open Data](https://registry.opendata.aws/visa/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- SmartAOI tải luồng TAR chính thức bằng `.venv/bin/python scripts/download_visa.py` và lưu PCB1–PCB4 cùng CSV phân tập dưới `datasets/raw/visa/`. Ảnh minh họa trong báo cáo là ảnh VisA đã phủ bản đồ bất thường do SmartAOI tính và có thể có đường viền mask gốc. Ghi công Amazon Science và các tác giả khi sử dụng lại ảnh.

## torchvision pretrained weights

- Backbone sử dụng ResNet-18 `IMAGENET1K_V1` và Wide ResNet-50-2 `IMAGENET1K_V2` do torchvision phát hành. Artifacts chứa các tensor trọng số dùng để trích đặc trưng. [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [Wide ResNet-50-2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)
- Mã nguồn torchvision dùng BSD-3-Clause. Tài liệu torchvision lưu ý trọng số có thể chịu điều khoản từ tập huấn luyện. Phạm vi quyền sử dụng hay phân phối trọng số cần được đối chiếu với điều khoản áp dụng cho ImageNet và model cụ thể. [Giấy phép mã nguồn](https://github.com/pytorch/vision/blob/main/LICENSE) · [Lưu ý về pretrained weights](https://docs.pytorch.org/vision/stable/models.html)

## RapidOCR models

- Adapter OCR sử dụng các tệp ONNX đi kèm `rapidocr-onnxruntime`: `ch_PP-OCRv4_det_infer.onnx` (phát hiện chữ), `ch_PP-OCRv4_rec_infer.onnx` (nhận dạng ký tự) và `ch_ppocr_mobile_v2.0_cls_infer.onnx` (hướng dòng chữ). Trọng số có nguồn gốc từ PaddleOCR và được phát hành theo Apache-2.0. Ghi công Baidu và các chủ sở hữu tương ứng của PaddleOCR cho trọng số. Khi phân phối lại cần giữ giấy phép và thông báo bản quyền áp dụng. [Thông báo giấy phép model của RapidOCR](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md) · [Giấy phép PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)
- Nhãn đánh giá là ảnh tổng hợp được tạo tại chỗ bằng script SmartAOI. Không cần tải dataset OCR bên ngoài.

## SolDef_AI

- Giấy phép GPL-3.0, xác nhận ngày 2026-11-26 qua metadata của Kaggle API (`kaggle datasets metadata`, trường `licenses`). Tải ẩn danh trả HTTP 404, nên dữ liệu chỉ được dùng bên trong kernel Kaggle (gắn trực tiếp vào kernel) và không được đưa vào repo. Trọng số `soldef_yolo11n` huấn luyện từ dữ liệu này nằm ngoài Git; nếu phân phối lại trọng số, cần xem xét điều kiện GPL-3.0 và trích dẫn bài báo. [Mục dữ liệu Kaggle](https://www.kaggle.com/datasets/mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection)
- Fontana, G., Calabrese, M., Agnusdei, L., Papadia, G. và Del Prete, A. (2024). *SolDef_AI: An Open Source PCB Dataset for Mask R-CNN Defect Detection in Soldering Processes of Electronic Components*. Journal of Manufacturing and Materials Processing, 8(3), 117. Dòng bản quyền của bài báo ghi CC BY 4.0 cho bài báo. Đối chiếu điều khoản của bản dữ liệu Kaggle cụ thể trước khi phân phối lại. [Bài báo và điều khoản CC BY](https://doi.org/10.3390/jmmp8030117)

## Ultralytics pretrained weights

- Các cấu hình khởi tạo bằng checkpoint detection COCO `yolo11n.pt`, `yolov8n.pt` hoặc `yolo11s.pt` do Ultralytics phát hành. Ultralytics công bố AGPL-3.0 cho trọng số và các mô hình huấn luyện, đồng thời cung cấp Enterprise License cho trường hợp cần điều khoản thương mại riêng. Khai báo MIT của SmartAOI áp dụng cho mã của dự án. Hãy kiểm tra điều khoản Ultralytics trước khi phân phối checkpoint hoặc ONNX đã fine-tune. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [YOLOv8](https://docs.ultralytics.com/models/yolov8/) · [Giấy phép Ultralytics](https://www.ultralytics.com/license)
- Công cụ xuất ONNX dùng OnnxSlim theo giấy phép MIT. [Giấy phép OnnxSlim](https://github.com/inisis/OnnxSlim/blob/main/LICENSE)
