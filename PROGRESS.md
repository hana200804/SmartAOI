# PROGRESS — Tiến độ

Ký hiệu: ✅ xong & đã kiểm chứng · 🟡 đang làm · ⬜ chưa bắt đầu · ❌ bị chặn (ghi lý do)

## Giai đoạn 1 — Môi trường, nghiên cứu, kiến trúc ✅

Môi trường (đo ngày 2026-11-25):
- Ubuntu 22.04.5, Intel i5-11400H (6 nhân/12 luồng), RAM 15 GiB (~5 GiB trống khi đang mở app desktop), không có swap
- NVIDIA RTX 3050 Laptop 4 GB, driver 580, CUDA 13.0
- Đĩa: **còn ~7 GB** (ràng buộc chính) → không dùng PaddlePaddle; VisA chỉ lấy pcb1–pcb4
- venv Python 3.12 bằng `uv` (hardlink từ cache): torch 2.15.0+cu132 (CUDA chạy được), torchvision 0.29.2,
  ultralytics 8.4.218, onnxruntime 1.32.0, OpenCV 4.14.0 (có sẵn QR + barcode), PySide6 6.12.0,
  pymodbus 3.16.2, SQLAlchemy 2.1.9, rapidocr-onnxruntime

Quyết định kỹ thuật: xem `docs/ARCHITECTURE.md` §5.

Dataset:
- DeepPCB đã tải (`datasets/raw/deeppcb`, 134 MB, MIT). 1.500 cặp ảnh mẫu/ảnh kiểm tra, 640×640, 6 lớp.
  Lưu ý của tác giả: phần lớn lỗi được **thêm nhân tạo** lên ảnh scan thật.
- VisA PCB1–4: giao cho W4.
- SolDef_AI (mối hàn SMT, gần nhất với AOI sau reflow): cần tài khoản Kaggle/Roboflow → làm trong notebook Colab.
- Colab: người dùng có từ ngày 2026-11-26; hôm nay chỉ huấn luyện thử trên GPU máy.

## Giai đoạn 2–8 (đang thực hiện theo đợt)

| Module | Worker | Trạng thái | Kiểm chứng của coordinator |
|---|---|---|---|
| Pipeline, InspectionService, AppContext, LineRunner, CLI, inspector factory | Claude | ✅ | 18 test (gồm 3 test tích hợp toàn dây chuyền) |
| Decision Engine, Recipe, Config, DB, KPI, xuất báo cáo | W2 | ✅ | 162 test |
| Camera, FrameGrabber, PLC simulator, Station (+ sửa 2 lỗi an toàn) | W3 | ✅ | 47 test (gồm tích hợp) |
| Golden sample (OpenCV) + đánh giá DeepPCB | W1 | ✅ | 27 test; F1 theo quy ước nhãn 92,8% (ORB, tập test); loại nhầm bo tốt mô phỏng 3/100 |
| Khung GUI (main window, i18n, theme, QtBridge, ImageViewer) | Claude | ✅ | chạy offscreen, chụp được 11 trang |
| Anomaly PatchCore/PaDiM (VisA) | W4 | 🟡 | — |
| YOLO + Colab + ONNX + benchmark | W5 | 🟡 | — |
| OCR / truy xuất | W6 | 🟡 | — |
| GUI trang dữ liệu (tổng quan, lịch sử, phân tích, recipe, log, cài đặt) | W2 | 🟡 | — |
| GUI trang vận hành (trực tiếp, hàng loạt, model, camera, PLC) | W3 | 🟡 | — |
| So sánh golden truyền thống vs PatchCore trên VisA | W1 | 🟡 | — |

Demo dây chuyền mô phỏng (đo 2026-11-26, `python -m app.cli demo --line deeppcb --units 20 --cycle 0.4`): 20/20 sản phẩm kết luận khớp nhãn (13 bo tốt mô phỏng → PASS, 7 bo lỗi thật → FAIL), 0 timeout PLC. Mẫu nhỏ — chỉ chứng minh hệ thống chạy đúng, không phải chỉ số chất lượng.

**Hạn chế đã biết:** căn chỉnh ảnh trả về phép biến đổi sai > 1,5 px trong 9/100 phép thử tổng hợp (tối đa 6,9 px) mà không phát hiện được → có thể gây loại nhầm (sai về phía an toàn).

### Lỗi tìm ra khi review (ghi lại để học)
1. **DeepPCB điểm thấp (W1):** không phải lỗi thuật toán. (a) Khung nhãn DeepPCB rộng ~35×33 px quanh lỗi vài px → khung blob sát lỗi có IoU < 0,33 dù 98,9% nhãn chứa blob; (b) lệch mép 0,5–2 px giữa ảnh mẫu/ảnh kiểm tra → cần dải dung sai (min/max filter). Đã thêm `ROI.edge_tolerance_px`.
2. **Fail-safe (W2):** anomaly score `NaN` → PASS (mọi so sánh với NaN đều sai). Sửa: điểm số không hợp lệ = lỗi hệ thống (`INVALID_SCORE`).
3. **Truy xuất (W2 tự phát hiện):** confidence `NaN` bị SQLite từ chối → bản ghi REVIEW mất khỏi lịch sử. Đã sửa (lưu NULL + giữ repr trong JSON).
4. **Fail-open (security review, W3):** PLC khởi động lại → part id đếm lại từ 1 → cache chống trùng trả PASS cũ cho sản phẩm mới chưa kiểm tra. Đã sửa bằng session epoch.
5. **Lộ mật khẩu RTSP (security review, W3):** `rtsp://user:pass@host` có thể vào log/DB. Đã sửa bằng `redact_uri`; còn token trong query string → đang sửa.
6. **Cổng golden quá chặt (tích hợp):** ROI toàn bo + ảnh lệch 1–3 px → mọi sản phẩm thành lỗi hệ thống. Sửa: loại vùng không phủ khỏi phép so sánh, chỉ báo lỗi khi độ phủ < 90%.
