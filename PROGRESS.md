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
| Pipeline + InspectionService (luồng nền, hàng đợi) | Claude | ✅ | 15 test qua |
| Decision Engine, Recipe, Config, DB, KPI, xuất báo cáo | W2 | 🟡 sửa lưu NaN | 158 test qua (gồm pipeline) |
| Camera, FrameGrabber, PLC simulator, Station | W3 | 🟡 sửa 2 lỗi an toàn | 26 test qua × 3 lần |
| Golden sample (OpenCV) | W1 | 🟡 sửa theo chẩn đoán | lần 1: P=2,1% R=14,1% → tìm ra nguyên nhân gốc |
| Anomaly PatchCore/PaDiM (VisA) | W4 | 🟡 | — |
| YOLO + Colab + ONNX + benchmark | W5 | 🟡 | — |
| OCR / truy xuất | W6 | 🟡 | — |

### Lỗi tìm ra khi review (ghi lại để học)
1. **DeepPCB điểm thấp (W1):** không phải lỗi thuật toán. (a) Khung nhãn DeepPCB rộng ~35×33 px quanh lỗi vài px → khung blob sát lỗi có IoU < 0,33 dù 98,9% nhãn chứa blob; (b) lệch mép 0,5–2 px giữa ảnh mẫu/ảnh kiểm tra → cần dải dung sai (min/max filter). Đã thêm `ROI.edge_tolerance_px`.
2. **Fail-safe (W2):** anomaly score `NaN` → PASS (mọi so sánh với NaN đều sai). Sửa: điểm số không hợp lệ = lỗi hệ thống (`INVALID_SCORE`).
3. **Truy xuất (W2 tự phát hiện):** confidence `NaN` bị SQLite từ chối → bản ghi REVIEW mất khỏi lịch sử. Đang sửa.
4. **Fail-open (security review, W3):** PLC khởi động lại → part id đếm lại từ 1 → cache chống trùng trả PASS cũ cho sản phẩm mới chưa kiểm tra. Đang sửa bằng session epoch.
5. **Lộ mật khẩu RTSP (security review, W3):** `rtsp://user:pass@host` có thể vào log/DB. Đang sửa bằng `redact_uri`.
