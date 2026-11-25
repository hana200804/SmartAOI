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

## Giai đoạn 2–8

Cập nhật bên dưới khi worker báo cáo.
