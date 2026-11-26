# PROGRESS — Tiến độ

Ký hiệu: ✅ xong & đã kiểm chứng · 🟡 làm một phần · ⬜ chưa làm · ❌ bị chặn (ghi lý do)

Trạng thái chốt ngày 2026-11-26 (nhánh `feat/roadmap-next`, sau đợt việc tiếp theo trong ROADMAP do worker Codex thực hiện).
Kiểm chứng cuối của coordinator: `CUDA_VISIBLE_DEVICES="" QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q` → **395 passed, 1 skipped**;
`ruff check .` và `ruff format --check .` sạch; ~25.200 dòng Python, 322 file trong git.

## Môi trường (đo 2026-11-25)
Ubuntu 22.04.5 · i5-11400H (6C/12T) · RAM 15 GiB · RTX 3050 Laptop 4 GB (CUDA 13.0) · đĩa còn ~4,5 GB (ràng buộc chính).
Python 3.12 (uv, hardlink từ cache): torch 2.15.0+cu132, ultralytics 8.4.218, onnxruntime 1.32.0, OpenCV 4.14.0, PySide6 6.12.0, pymodbus 3.16.2, SQLAlchemy 2.1.9, rapidocr-onnxruntime.

## Trạng thái theo giai đoạn

| GĐ | Nội dung | Trạng thái | Bằng chứng |
|---:|---|---|---|
| 1 | Khảo sát, kiến trúc, hợp đồng interface | ✅ | `docs/ARCHITECTURE.md`, `AGENTS.md`, `core/models.py` |
| 2 | Golden sample (OpenCV), Decision Engine, recipe, DB | ✅ | `docs/reports/GOLDEN_EVAL.md`, `docs/DATABASE.md` |
| 3 | DeepPCB → YOLO, huấn luyện, Kaggle/Colab, ONNX | ✅ | huấn luyện đầy đủ 120 epoch trên Kaggle T4: 6 model DeepPCB + YOLO11n SolDef_AI — `docs/reports/DETECTION_EVAL.md` |
| 4 | Anomaly (PatchCore/PaDiM, VisA PCB1–4), OCR | ✅ | `docs/reports/ANOMALY_EVAL.md`, `docs/OCR.md` |
| 5 | GUI HMI 11 màn hình, dashboard, lịch sử, xuất báo cáo | ✅ | `assets/screenshots/` (22 ảnh chụp từ app thật, VI/EN) |
| 6 | Camera adapter, PLC simulator Modbus TCP, station, dây chuyền demo | ✅ | `docs/PLC_INTERFACE.md`, test tích hợp đầu-cuối |
| 7 | Benchmark, soak test, sửa lỗi | ✅ | `docs/reports/BENCHMARK.md` |
| 8 | Tài liệu, README EN/VI, portfolio, phỏng vấn | ✅ | `README.md`, `docs/PROJECT_EXPLAINED.md`, `docs/INTERVIEW_QA.md`, `docs/CV_PORTFOLIO.md` |

## Kết quả đo chính (nguồn: file JSON; kiểm toán bằng `scripts/check_doc_numbers.py`)

| Hạng mục | Kết quả | Nguồn |
|---|---|---|
| Golden sample trên DeepPCB (tập test, ORB, chấm theo quy ước khung nhãn) | F1 92,8% | `evaluation/reports/golden_deeppcb.json` |
| Golden: loại nhầm bo tốt (template + nhiễu **tổng hợp**) | 3/100 | như trên |
| PatchCore WRN50 trên VisA (AUROC ảnh) | PCB1 0,942 · PCB2 0,919 · PCB3 0,935 · PCB4 0,991 | `evaluation/reports/anomaly_visa.json` |
| Ablation memory bank PatchCore | AUROC ảnh trung bình 0,858 → 0,923 | `anomaly_visa_ablation.json` |
| Điểm vận hành cấp dây chuyền VisA (DecisionEngine thật) | tỷ lệ lọt lỗi PCB1–4: 12% / 20% / 22% / 2% | `anomaly_line_operating_point.json` |
| YOLO11n 120 epoch (ONNX, DeepPCB `official` test) | mAP50 0,9674 · ở ngưỡng 0,25 **loại oan 30,0%** mẫu tốt | `detection_deeppcb_yolo11n_official.json` |
| YOLO11n, ngưỡng 0,80 chọn trên validation | test: loại oan 4,0% · 2/500 ảnh lỗi bị lọt · recall hộp 0,7666 | `detection_threshold_deeppcb_yolo11n_official.json` |
| YOLO11n SolDef_AI (mối hàn SMT, chia theo ảnh — có thể rò rỉ) | mAP50 0,7791 trên 86 ảnh test | `detection_soldef_yolo11n.json` |
| Độ trễ YOLO11n 640 px trên máy phát triển | P95 74,27 ms ONNX CPU · 13,94 ms PyTorch CUDA | `detector_benchmark_yolo11n_official.json` |
| Độ trễ qua `DetectorInspector.inspect` (640 px) | P95 50,75 ms ONNX CPU · 8,01 ms PyTorch CUDA (backend mới `detector_backend: cuda`) | `detector_benchmark_yolo11n_official_inspector.json` |
| Golden + YOLO so với chỉ golden (DeepPCB test, 500 ảnh lỗi + 500 mẫu tốt) | lọt lỗi 0% ở cả hai; YOLO thêm loại oan 0% → 4% và REVIEW mẫu tốt 0,4% → 12,4% | `decision_line_deeppcb.json` |
| Kiểm tra căn chỉnh golden mới | phát hiện và căn sửa 8/9 ca căn chỉnh sai; 0/88 ca đúng bị gắn cờ; lọt lỗi giữ 0/500 | `golden_deeppcb_after_latency_optimization.json` |
| Độ trễ golden đầu-cuối (100 mẫu, CPU) | P50 107,4 → 97,7 ms; P95 204,2 → 215,5 ms (chưa cải thiện) | `e2e_latency_golden_only_*.json` |
| Fusion golden + PatchCore trên VisA PCB2 (test giữ riêng, CPU) | lọt lỗi 23,33% → 15,00%, loại nhầm 0%; p = 0,03125 chưa đạt ngưỡng Bonferroni | `anomaly_escape_study.json`, `anomaly_fusion_pcb2.json` |
| OCR trên nhãn **tổng hợp** | QR 80,3% · EAN-13 57,5% · serial OCR 89,6% | `ocr_synthetic.json` |
| Soak 10 phút (DeepPCB, VisA CUDA) + 5 phút tiêm lỗi | 745/744/372 part khớp PLC = station = DB; 0 timeout; 0 PASS khi lỗi camera; không thấy RSS tăng sau khởi động | `benchmarks/reports/soak_*.json` |
| Độ trễ trigger → PLC nhận (P95) | ~207 ms (golden CPU / PatchCore CUDA) — **chưa đạt** < 100 ms | `benchmarks/reports/e2e_latency.json` |

## Đối chiếu tiêu chí nghiệm thu (mục 16 của yêu cầu)

| Tiêu chí | Trạng thái | Ghi chú |
|---|---|---|
| Cài từ môi trường sạch theo tài liệu | ✅ | clone sạch → `uv venv` → cài → 321 passed + demo; tải dataset qua mạng chưa chạy lại toàn bộ (dùng symlink vì đĩa hẹp) — `docs/INSTALL.md` |
| Phần mềm khởi động | ✅ | `python -m app.gui.main`, `python -m app.cli demo …` |
| Pipeline kiểm tra ảnh thật hoạt động | ✅ | golden + anomaly + OCR + detector ONNX |
| Phát hiện / định vị lỗi | ✅ | bounding box, heatmap, contour |
| Kết quả đánh giá từ dữ liệu phù hợp | ✅ | DeepPCB, VisA, SolDef_AI (công khai); YOLO huấn luyện đầy đủ |
| Decision Engine đúng | ✅ | test theo bảng quyết định + fail-safe NaN |
| Nguồn ảnh mô phỏng | ✅ | `DatasetConveyorSource`, có tiêm lỗi |
| PLC Simulator | ✅ | Modbus TCP, handshake, heartbeat, chống trùng theo phiên |
| DB lưu & truy xuất | ✅ | SQLite, truy xuất theo serial, audit log |
| Dashboard dữ liệu thật | ✅ | KPI, FPY, Pareto, xu hướng theo giờ VN |
| Test cốt lõi qua | ✅ | 395 passed, 1 skipped |
| Chế độ demo dễ dùng | ✅ | `scripts/setup.sh`, `app.cli demo`, GUI `--start-line` |
| Tài liệu kỹ thuật | ✅ | 17 tài liệu + 6 báo cáo đánh giá |
| Ghi rõ phần chưa xong | ✅ | mục dưới + `docs/LIMITATIONS.md` |

## Chưa hoàn thành / hạn chế quan trọng
- 🟡 **Detector YOLO chưa đủ để tự cho PASS:** ở ngưỡng 0,80 loại oan 4,0% nhưng sót ~23% hộp lỗi. Trên DeepPCB, thêm YOLO vào golden không giảm lọt lỗi (0% → 0%) mà tăng loại oan lên 4%, nên recipe demo mặc định vẫn chỉ dùng golden; golden + YOLO nằm ở recipe riêng `deeppcb_golden_yolo` (`docs/reports/DECISION_DETECTOR.md`).
- 🟡 SolDef_AI chia theo ảnh (không có mã bo, mỗi linh kiện 3 góc chụp) → số đo có thể lạc quan; chưa có ảnh bo tốt riêng để đo loại oan.
- ⬜ Camera công nghiệp, PLC thật, MES/OPC UA, PostgreSQL chạy thật: chưa thử (chỉ có adapter/khung).
- ⬜ Data Matrix chưa hỗ trợ; barcode EAN-13 yếu (57,5% trên nhãn tổng hợp).
- 🟡 Tỷ lệ lọt lỗi anomaly 12–22% (PCB1–3) → chưa đủ để PASS tự động. Fusion golden + PatchCore chỉ cải thiện PCB2 (23,33% → 15,00%, chưa có ý nghĩa thống kê); PCB1 và PCB3 không có biến thể được chọn trên validation.
- 🟡 Độ trễ P95 ~207 ms trên máy này; golden giảm P50 khoảng 10 ms nhưng P95 chưa giảm. Detector đã có đường CUDA nhưng mặc định vẫn ONNX CPU.
- 🟡 Kiểm tra căn chỉnh mới bắt 8/9 ca căn chỉnh sai trong phép thử tổng hợp; còn 1 ca vượt ngưỡng không bị phát hiện.
- 🟡 Vòng học chủ động (xuất ảnh REVIEW → LabelMe → gộp vào train) mới kiểm thử trên dữ liệu tổng hợp; chưa chạy với ảnh dây chuyền và chưa huấn luyện lại.
- ⬜ Data Matrix: cần thư viện giải mã (đề xuất `zxing-cpp`), chưa cài vì chờ người dùng duyệt.
- ⚠️ GPU RTX 3050 trên máy phát triển gặp lỗi NVIDIA Xid 31 khi chạy PatchCore CUDA dài, buộc khởi động lại máy; các phép đo anomaly cuối chạy trên CPU.
- Windows chưa thử. Chi tiết: `docs/LIMITATIONS.md`.

## Lỗi tìm ra khi review/kiểm chứng (đã sửa, có test)
1. **DeepPCB điểm thấp:** không phải lỗi thuật toán — khung nhãn DeepPCB rộng ~35×33 px quanh lỗi vài px + lệch mép 0,5–2 px → thêm dải dung sai, chấm 3 cách tách bạch. F1 3,6% → 92,8%.
2. **Fail-safe:** anomaly score `NaN` → PASS. Sửa: điểm không hợp lệ = lỗi hệ thống (`INVALID_SCORE`).
3. **Truy xuất:** confidence `NaN` bị SQLite từ chối → bản ghi REVIEW mất. Sửa: lưu NULL + giữ repr trong JSON.
4. **Fail-open (security review):** PLC khởi động lại → part id đếm lại → cache trả PASS cũ cho sản phẩm chưa kiểm tra. Sửa: cache theo phiên (epoch).
5. **Lộ thông tin camera (security review, 3 lần):** userinfo trong RTSP, token trong query, URI thô trên trang Cài đặt. Sửa: `redact_uri`, ẩn trên GUI.
6. **Cổng độ phủ golden quá chặt:** mọi sản phẩm lệch 1–3 px thành lỗi hệ thống. Sửa: loại vùng không phủ, chỉ lỗi khi độ phủ < 90%.
7. **PatchCore memory bank ~819 patch:** giả thuyết từ review, xác nhận bằng ablation 30 lượt → AUROC ảnh TB 0,858 → 0,923.
8. **Điểm anomaly bị nén:** 15/16 sản phẩm thành REVIEW → hiệu chỉnh theo phân tán của mẫu tốt hiệu chỉnh.
9. **Race khi dừng dây chuyền:** sản phẩm hoàn tất sau `stop()` (test flaky) → `stop()` chờ sản phẩm đang xử lý.
10. **KPI:** lượt/giờ ngoại suy từ 9 giây; xu hướng theo UTC → chỉ tính khi ≥ 10 phút; giờ địa phương cấu hình được.
11. **Test flaky float32:** batch vs đơn lệch 1e-5 do kernel → dung sai 1e-4 có ghi chú.
12. **Lỗi GPU Kaggle giữa chừng** (`CUDA unspecified launch failure`) làm hỏng 2 bước → kernel ghi trạng thái từng bước, đóng gói kết quả sau mỗi model, chạy lại riêng bước lỗi.
13. **Kernel có thể chạy mã từ dataset khác** (security review) → ghim nguồn mã vào đúng dataset `smartaoi-code`; sửa thêm vì Kaggle tự giải nén zip.
14. **Kiểm tra căn chỉnh làm hỏng đăng ký ảnh VisA** (chỉ 2/3 ảnh căn được trong `test_golden_visa`) khi đang làm dở → sửa trong `vision/alignment/validation.py`, test qua.
15. **Bật detector trong recipe demo mặc định** làm mọi bo thành REVIEW khi clone mới (model không có trong git) và tăng loại oan → tách sang recipe riêng `deeppcb_golden_yolo`.

## Phiên làm việc sau
Đọc `AGENTS.md` (luật + phân công), `ROADMAP.md` (việc tiếp theo), mục "Chưa hoàn thành" ở trên. PR #1, #2 đã merge vào `main`; kết quả huấn luyện Kaggle ở PR #3 (`feat/kaggle-training`); đợt việc ROADMAP tiếp theo trên nhánh `feat/roadmap-next` (xếp chồng lên PR #3).
