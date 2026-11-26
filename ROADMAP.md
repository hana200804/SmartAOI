# ROADMAP

Mô hình thực thi: một coordinator (Claude) giữ hợp đồng interface, tích hợp và kiểm chứng; các worker
Codex (điều phối qua Orca) viết module song song, mỗi worker sở hữu nhóm file riêng (xem `AGENTS.md`).

| GĐ | Phạm vi | Trạng thái |
|---:|---------|-----------|
| 1 | Khảo sát môi trường, nghiên cứu, kiến trúc, hợp đồng, khung repo | ✅ |
| 2 | MVP: golden sample, decision engine, recipe, DB | ✅ |
| 3 | Dataset DeepPCB → YOLO, huấn luyện (Kaggle), ONNX | ✅ |
| 4 | Anomaly (PatchCore/PaDiM, VisA), OCR | ✅ |
| 5 | GUI HMI, dashboard, lịch sử, xuất báo cáo | ✅ |
| 6 | Camera adapter, PLC simulator, station, dây chuyền demo | ✅ |
| 7 | Benchmark, soak test, sửa lỗi | ✅ |
| 8 | Tài liệu, README EN/VI, portfolio, phỏng vấn | ✅ |

## Việc tiếp theo (ưu tiên giảm rủi ro trước)

1. **Đưa detector vào recipe một cách an toàn:** bật YOLO11n `official` ở ngưỡng 0,80 kèm golden sample; phát hiện dưới ngưỡng → REVIEW thay vì PASS. Cần thêm mẫu tốt để chọn ngưỡng ổn định hơn (validation hiện chỉ 100 ảnh). Thêm đường GPU cho inspector (P95 ~14 ms so với ~74 ms CPU).
   SolDef_AI: cần mã linh kiện để chia tập không rò rỉ trước khi tin số đo.
2. **Giảm độ trễ golden** (khâu nặng nhất, P50 ~94 ms CPU): bỏ ECC khi sai số ORB đủ nhỏ, căn chỉnh trên ảnh thu nhỏ, cache keypoint của golden, đo lại `benchmarks/e2e_latency.py`.
3. **Giảm tỷ lệ lọt lỗi anomaly** (PCB1–3: 12–22%): kết hợp golden + PatchCore (golden mạnh hơn ở PCB2 theo `CLASSICAL_VS_DL.md`), ensemble theo ROI, dữ liệu hiệu chỉnh lớn hơn.
4. **Phát hiện căn chỉnh sai** (9/100 trường hợp lọt): kiểm tra dư sai độc lập / fiducial → REVIEW.
5. Barcode/Data Matrix: thêm bộ đọc chuyên dụng (libdmtx hoặc thương mại).
6. Tích hợp thật: adapter GenICam/Harvesters, PLC thật ở chế độ `allow_real_device`, OPC UA cho MES, PostgreSQL.
7. Vòng học chủ động: ảnh REVIEW → người vận hành gán nhãn → huấn luyện lại.
