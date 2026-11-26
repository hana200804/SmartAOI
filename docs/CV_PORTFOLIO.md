# SmartAOI trong CV và portfolio

Giữ các động từ đúng với phần mình thực hiện. Nếu phỏng vấn về một module do người khác trong dự án làm, mô tả mình đã tích hợp, review hay đánh giá đến đâu. Có thể dùng bản tiếng Anh bên dưới cho CV và trang GitHub.

## Mục dự án bằng tiếng Việt

**SmartAOI | Nguyên mẫu kiểm tra quang học PCB/SMT**  
Python, OpenCV, PyTorch, ONNX Runtime, PySide6, Modbus TCP, SQLite

- Xây dựng nguyên mẫu trạm AOI từ trigger Modbus TCP và ảnh camera mô phỏng đến quyết định `PASS/FAIL/REVIEW`, HMI và truy xuất theo serial.
- Đánh giá Golden Sample trên DeepPCB public test. Với ORB, F1 định vị **92,797% theo hộp giãn để khớp quy ước nhãn** và **6,205% với hộp sát**. [JSON `test.orb.{convention_matched,strict}.class_agnostic.f1`](../evaluation/reports/golden_deeppcb.json)
- So sánh Golden Sample với PatchCore và PaDiM trên VisA. PatchCore Wide ResNet-50-2 đạt **AUROC ảnh 0,9416 trên PCB1 official test**. [JSON `results[class=pcb1,method=patchcore,backbone=wide_resnet50_2].image_auroc`](../evaluation/reports/anomaly_visa.json)
- Kiểm thử xử lý lỗi camera, lỗi model và trạng thái PLC. Lượt demo mô phỏng DeepPCB khớp nhãn **20/20** sản phẩm, gồm ảnh tốt tổng hợp và ảnh lỗi từ dataset. [Lệnh và đầu ra đối chiếu manifest](DEMO_VIDEO_SCRIPT.md#đầu-ra-kiểm-chứng)

## English CV entry

**SmartAOI | PCB/SMT Automated Optical Inspection Prototype**  
Python, OpenCV, PyTorch, ONNX Runtime, PySide6, Modbus TCP, SQLite

- Built an AOI prototype that connects simulated Modbus TCP triggers and camera input to fail-safe `PASS/FAIL/REVIEW` decisions, an operator HMI, and serial-based traceability.
- Evaluated ORB-aligned golden-sample inspection on the public DeepPCB test split, reporting **92.797% localization F1 with annotation-convention expansion** and **6.205% with tight boxes**. [JSON `test.orb.{convention_matched,strict}.class_agnostic.f1`](../evaluation/reports/golden_deeppcb.json)
- Compared classical and deep anomaly detection on public VisA PCB data. PatchCore with Wide ResNet-50-2 achieved **0.9416 image AUROC on the official PCB1 test split**. [JSON `results[class=pcb1,method=patchcore,backbone=wide_resnet50_2].image_auroc`](../evaluation/reports/anomaly_visa.json)
- Verified fault handling and end-to-end traceability. A small simulated DeepPCB run matched **20/20 manifest labels**, using synthetic good samples and annotated defective dataset images. [Commands and observed agreement](DEMO_VIDEO_SCRIPT.md#đầu-ra-kiểm-chứng)

Các con số DeepPCB đến từ `.venv/bin/python -m evaluation.golden_eval_deeppcb`. Lượt PatchCore dùng `.venv/bin/python -m evaluation.anomaly_eval_visa` với tham số thư mục đích ghi trong trường `command`. Chỉ so chỉ số khi đã nêu rõ dataset, tầng đo và điều kiện. [Báo cáo Golden](reports/GOLDEN_EVAL.md) · [Báo cáo anomaly](reports/ANOMALY_EVAL.md)

## Mô tả kho GitHub

> Simulated PCB/SMT AOI station with OpenCV golden-sample inspection, YOLO, anomaly detection, Modbus TCP, and a desktop operator HMI.

**Topics** — `automated-optical-inspection`, `pcb-inspection`, `smt`, `machine-vision`, `opencv`, `anomaly-detection`, `patchcore`, `yolo`, `onnx-runtime`, `modbus-tcp`, `industrial-automation`, `pyside6`.

## Bài đăng LinkedIn

> Mình xây dựng SmartAOI để tìm hiểu cách một trạm kiểm tra quang học trong sản xuất điện tử đi từ tín hiệu trigger đến quyết định giữ, loại hoặc cho qua một bo. Bản demo dùng PLC, băng tải và camera mô phỏng. Người vận hành có thể xem ảnh lỗi, lịch sử theo serial và Pareto.
>
> Bài học rõ nhất đến từ DeepPCB. Cùng một tập phát hiện, cách tính F1 thay đổi mạnh khi hộp dự đoán sát lỗi được đối chiếu với hộp nhãn có chừa lề. Mình công bố riêng cả hai phép chấm và tỷ lệ trúng tâm. Một nhánh mình cũng kiểm tra kỹ là khi camera hoặc suy luận gặp lỗi, hệ thống phải đưa bo sang xác minh.
>
> Repo có mã, lệnh tái hiện, báo cáo và giới hạn của từng bài đo. Mình quan tâm đến công việc machine vision, tự động hóa và kỹ thuật quy trình SMT trong các nhà máy điện tử.

Khi đăng, đính liên kết repo của mình và video đã quay. [Báo cáo đối chiếu hộp](reports/GOLDEN_EVAL.md) · [Kịch bản video](DEMO_VIDEO_SCRIPT.md)
