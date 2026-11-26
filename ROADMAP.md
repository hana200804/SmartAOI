# ROADMAP

Mô hình thực thi: một coordinator (Claude) giữ hợp đồng interface, tích hợp và kiểm chứng; các worker
Codex (điều phối qua Orca) viết module song song, mỗi worker sở hữu nhóm file riêng (xem `AGENTS.md`).

| GĐ | Phạm vi | Trạng thái |
|---:|---------|-----------|
| 1 | Khảo sát môi trường, nghiên cứu, kiến trúc, hợp đồng, khung repo | ✅ |
| 2 | MVP: golden sample, decision engine, recipe, DB | ✅ |
| 3 | Dataset DeepPCB → YOLO, huấn luyện, Colab, ONNX | 🟡 chỉ smoke 4 epoch — **chờ Colab** |
| 4 | Anomaly (PatchCore/PaDiM, VisA), OCR | ✅ |
| 5 | GUI HMI, dashboard, lịch sử, xuất báo cáo | ✅ |
| 6 | Camera adapter, PLC simulator, station, dây chuyền demo | ✅ |
| 7 | Benchmark, soak test, sửa lỗi | ✅ |
| 8 | Tài liệu, README EN/VI, portfolio, phỏng vấn | ✅ |

## Việc tiếp theo (ưu tiên giảm rủi ro trước)

1. **Huấn luyện trên Colab** (`training/colab/SmartAOI_Train_Colab.ipynb`): YOLOv8n vs YOLO11n vs YOLO11s trên DeepPCB (cả 2 cách chia tập), rồi SolDef_AI (cần `kaggle.json`). Chạy lại `evaluation/detection_eval.py` và `benchmarks/bench_detector.py`, cập nhật `docs/reports/DETECTION_EVAL.md`. Tiêu chí: giảm loại oan trên template tốt (hiện 52,4%).
2. **Giảm độ trễ golden** (khâu nặng nhất, P50 ~94 ms CPU): bỏ ECC khi sai số ORB đủ nhỏ, căn chỉnh trên ảnh thu nhỏ, cache keypoint của golden, đo lại `benchmarks/e2e_latency.py`.
3. **Giảm tỷ lệ lọt lỗi anomaly** (PCB1–3: 12–22%): kết hợp golden + PatchCore (golden mạnh hơn ở PCB2 theo `CLASSICAL_VS_DL.md`), ensemble theo ROI, dữ liệu hiệu chỉnh lớn hơn.
4. **Phát hiện căn chỉnh sai** (9/100 trường hợp lọt): kiểm tra dư sai độc lập / fiducial → REVIEW.
5. Barcode/Data Matrix: thêm bộ đọc chuyên dụng (libdmtx hoặc thương mại).
6. Tích hợp thật: adapter GenICam/Harvesters, PLC thật ở chế độ `allow_real_device`, OPC UA cho MES, PostgreSQL.
7. Vòng học chủ động: ảnh REVIEW → người vận hành gán nhãn → huấn luyện lại.
