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

## Đợt đã làm (nhánh `feat/roadmap-next`, 2026-11-26)

| Việc | Kết quả | Bằng chứng |
|---|---|---|
| Đưa detector vào recipe an toàn | ✅ Recipe riêng `deeppcb_golden_yolo`: YOLO ≥ 0,80 → FAIL, 0,60–0,80 → REVIEW; thiếu model → REVIEW. Trên DeepPCB không giảm lọt lỗi nên demo mặc định vẫn chỉ golden | `docs/reports/DECISION_DETECTOR.md` |
| Đường GPU cho detector | ✅ `detector_backend: cuda`, trùng ONNX (ΔmAP50 +0,000017), P95 8,01 ms | `docs/reports/DETECTION_EVAL.md` |
| Phát hiện căn chỉnh sai | 🟡 bắt 8/9 ca, còn 1 ca | `docs/reports/GOLDEN_EVAL.md` |
| Giảm độ trễ golden | 🟡 P50 −10 ms, P95 chưa giảm | `docs/reports/GOLDEN_EVAL.md` |
| Giảm lọt lỗi anomaly | 🟡 chỉ PCB2 cải thiện (fusion golden + PatchCore, recipe `visa_pcb2_fusion_demo`) | `docs/reports/ANOMALY_EVAL.md` |
| Vòng học chủ động | 🟡 export/merge có test trên dữ liệu tổng hợp | `docs/TRAINING.md` |

## Việc tiếp theo (ưu tiên giảm rủi ro trước)

1. **Data Matrix:** cài bộ giải `zxing-cpp` (cần người dùng duyệt), thêm vào `vision/ocr/codes.py`, đánh giá trên nhãn tổng hợp + ảnh thật.
2. **Độ trễ P95 golden** (204–216 ms): tìm nguồn đuôi dài (GC, cấp phát, căn chỉnh fallback), đo 300+ mẫu.
3. **Lọt lỗi anomaly PCB1/PCB3:** cần dữ liệu có nhãn lớn hơn; fusion PCB2 cần tập test lớn hơn để có ý nghĩa thống kê.
4. **Ca căn chỉnh sai còn lại (1/9):** fiducial thật hoặc kiểm tra dư sai độc lập thứ hai.
5. **Chạy vòng học chủ động với ảnh REVIEW thật** và huấn luyện lại YOLO; đo trước/sau trên test giữ nguyên.
6. Tích hợp thật: adapter GenICam/Harvesters, PLC thật ở chế độ `allow_real_device`, OPC UA cho MES, PostgreSQL.
7. SolDef_AI: cần mã linh kiện để chia tập không rò rỉ trước khi tin số đo.
