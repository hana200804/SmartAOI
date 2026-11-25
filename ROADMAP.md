# ROADMAP

Mô hình thực thi: một coordinator (Claude) giữ hợp đồng interface, tích hợp và kiểm chứng; các worker
Codex (điều phối qua Orca) viết module song song, mỗi worker sở hữu nhóm file riêng (xem `AGENTS.md`).

| GĐ | Phạm vi | Ai làm | Điều kiện hoàn thành |
|---:|---------|--------|----------------------|
| 1 | Khảo sát môi trường, nghiên cứu, kiến trúc, hợp đồng, khung repo | Claude | hợp đồng import được; có `AGENTS.md`, `docs/ARCHITECTURE.md` |
| 2 | MVP: inspector golden sample (OpenCV), decision engine, recipe, DB | Codex W1, W2 | unit test qua; phương pháp golden được đánh giá trên cặp ảnh DeepPCB |
| 3 | Chuẩn bị dataset (DeepPCB → YOLO, chia tập chống rò rỉ), script huấn luyện, notebook Colab, huấn luyện thử, ONNX | Codex W5 | pipeline chạy đầu-cuối; huấn luyện đầy đủ để trên Colab |
| 4 | Anomaly detection (PatchCore vs PaDiM trên VisA PCB1–4), OCR (QR/barcode/serial) | Codex W4, W6 | đo AUROC trên tập test VisA; test OCR qua |
| 5 | GUI (HMI PySide6), dashboard (KPI, Pareto, xu hướng), lịch sử, xuất báo cáo | Codex đợt 3 | GUI chạy trên dữ liệu DB thật; ảnh chụp màn hình từ app thật |
| 6 | Adapter camera, PLC simulator (Modbus TCP), station controller, dây chuyền demo | Codex W3 + Claude tích hợp | demo chạy: PLC mô phỏng → trigger → kiểm tra → kết quả → DB → dashboard |
| 7 | Benchmark (PyTorch vs ONNX, độ trễ P50/P95/P99, RAM/VRAM), soak test, sửa lỗi | Codex + Claude | test cốt lõi qua; có file JSON benchmark |
| 8 | Tài liệu, README EN/VI, sơ đồ, portfolio, CV, câu hỏi phỏng vấn, kịch bản video | Codex + Claude review | tài liệu chỉ trích số liệu đã đo |

## Việc để sau

- Adapter GenICam/Harvesters cho camera công nghiệp thật (interface đã có; cần phần cứng).
- OPC UA server tích hợp MES (`asyncua`), cấu hình triển khai PostgreSQL.
- Huấn luyện YOLO đầy đủ trên SolDef_AI (mối hàn SMT) + DeepPCB trên Colab GPU, rồi chạy lại đánh giá.
- Vòng học chủ động: ảnh REVIEW → người vận hành gán nhãn → huấn luyện lại.
