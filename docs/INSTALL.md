# Cài đặt SmartAOI

Hướng dẫn này dành cho Linux. Chạy các lệnh từ thư mục gốc kho mã. Giao diện cần phiên desktop để hiển thị, còn CLI và bộ kiểm thử có thể chạy không cần màn hình.

## Chuẩn bị môi trường

- Cần Git, Bash và Python 3.11 hoặc 3.12. Cài `uv` để quản lý môi trường và dùng lại cache gói. Nếu máy không có `uv`, script dùng `venv` và `pip` đi kèm Python. [Cài uv](https://docs.astral.sh/uv/getting-started/installation/)
- Cần `curl` và `unzip` khi tải DeepPCB lần đầu. Cần kết nối đến nguồn gói đã chọn, GitHub codeload và máy chủ VisA nếu tải dữ liệu. Khi tải VisA, script đọc luồng TAR chính thức và chỉ lưu các nhóm PCB, CSV phân tập cùng tài liệu đi kèm. Nên chọn `--skip-visa` nếu chỉ cần demo DeepPCB và muốn giảm lưu lượng.
- Dùng bản CPU để chạy demo trên máy không có GPU tương thích. Với CUDA, chọn bộ PyTorch phù hợp driver NVIDIA của máy và kiểm tra PyTorch nhận GPU trước khi chạy tác vụ cần CUDA. [Bộ chọn gói PyTorch](https://pytorch.org/get-started/locally/)

## Cài bằng script

```bash
git clone https://github.com/hana200804/SmartAOI.git
cd SmartAOI
bash scripts/setup.sh --cpu-only
```

Script tạo hoặc dùng lại `.venv` có phiên bản Python hợp lệ, cài `.[gui,ml,ocr,dev]`, chuẩn bị dataset, tạo manifest và ảnh demo, rồi chạy `pytest -q`. Qt dùng `offscreen` cho test nếu chưa đặt `QT_QPA_PLATFORM`. Chạy lại cùng lựa chọn sẽ dùng lại dataset hoàn chỉnh và model demo đã có. [Script cài đặt](../scripts/setup.sh) · [Script tải dữ liệu](../scripts/download_datasets.sh)

| Lựa chọn | Lệnh |
| --- | --- |
| Demo DeepPCB và VisA, dùng gói mặc định | `bash scripts/setup.sh` |
| Chỉ chuẩn bị dữ liệu demo DeepPCB với PyTorch CPU | `bash scripts/setup.sh --cpu-only --skip-visa` |
| Tạo model PatchCore cho demo VisA PCB1 nếu còn thiếu | `bash scripts/setup.sh --cpu-only --fit-patchcore` |
| Kiểm tra hoặc tải dataset khi môi trường đã có | `bash scripts/download_datasets.sh` |

Với `--cpu-only`, `uv` chọn backend CPU. Nhánh `pip` cài Torch và torchvision từ index CPU chính thức trước khi cài các extras của dự án. Dùng một `.venv` mới khi đổi giữa bản CPU và CUDA để tránh giữ các phụ thuộc của bản cũ. [PyTorch với uv](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

Để yêu cầu `uv` chọn backend phù hợp thiết bị, bắt đầu từ `.venv` mới và chạy `UV_TORCH_BACKEND=auto bash scripts/setup.sh`. Kiểm tra bản đã cài bằng các lệnh sau.

```bash
.venv/bin/python --version
.venv/bin/python -c 'import torch; print(torch.__version__); print("CUDA build:", torch.version.cuda); print("CUDA available:", torch.cuda.is_available())'
```

Mặc định hệ thống dùng recipe DeepPCB với ảnh mẫu. Tùy chọn `--fit-patchcore` dùng ảnh normal VisA PCB1 để tạo `models/patchcore_visa_pcb1.pt` cho recipe demo, với hiệu chỉnh từ phần normal giữ riêng. Lần fit đầu có thể tải trọng số ResNet-18 nếu cache trống. Model tạo theo tùy chọn này là model demo với bộ tham số riêng. Dùng báo cáo đánh giá VisA để xem kết quả thí nghiệm đã công bố. [Recipe PCB1](../configs/recipes/visa_pcb1_demo.yaml) · [Đánh giá bất thường](reports/ANOMALY_EVAL.md)

## Chạy lần đầu

```bash
.venv/bin/python -m app.cli demo --line deeppcb --units 5
.venv/bin/python -m app.gui.main
```

CLI in kết quả từng sản phẩm với nhãn `[SIMULATED]` và phần tổng kết. Dừng CLI trước khi bắt đầu mô phỏng trong HMI để giải phóng cổng của PLC. DeepPCB cần manifest và thư viện ảnh mẫu do `scripts/build_demo_assets.py` tạo. Với VisA, chạy script bằng `--fit-patchcore` trước khi chọn dây chuyền `visa`.

| Đường dẫn | Nội dung |
| --- | --- |
| `datasets/raw/deeppcb/PCBData/` | Ảnh và split gốc của DeepPCB |
| `datasets/raw/visa/` | Các lớp PCB, mặt nạ và CSV của VisA |
| `datasets/processed/demo_deeppcb/` và `datasets/processed/demo_visa_pcb1/` | Manifest và dữ liệu dùng cho camera mô phỏng |
| `models/` | Model tạo tại máy hoặc checkpoint đã tải |
| `data/` | SQLite và ảnh kết quả theo chính sách lưu cấu hình mặc định |

## Khắc phục sự cố

| Triệu chứng | Cách xử lý |
| --- | --- |
| Thiếu Python hoặc `.venv` không dùng được | Kiểm tra `python3.12 --version` hoặc `python3.11 --version`. Với pip, bản Python phải có `venv` và `ensurepip`. Nếu môi trường cũ sai phiên bản, di chuyển riêng thư mục `.venv` sang tên khác rồi chạy lại script. |
| Backend CPU/CUDA sai hoặc `torch.cuda.is_available()` trả `False` | Kiểm tra `nvidia-smi` và lệnh chẩn đoán PyTorch ở trên. Chọn gói khớp driver hoặc tạo lại `.venv` với `--cpu-only` cho demo CPU. Nếu `uv` báo thiếu tùy chọn `--torch-backend`, cập nhật `uv` hoặc dùng nhánh pip. |
| Không đủ đĩa hoặc cache bị sao chép | Kiểm tra `df -h .` và `du -sh datasets ~/.cache/uv`. `UV_LINK_MODE=hardlink` dùng được khi cache và môi trường cùng hệ thống tệp. Dùng `--skip-visa` nếu chỉ cần DeepPCB. ZIP DeepPCB được giải nén trong thư mục tạm và dọn sau bước tải. [Cache uv](https://docs.astral.sh/uv/concepts/cache/) |
| Thiếu dữ liệu hoặc báo `Demo assets missing` | Chạy `bash scripts/download_datasets.sh`, rồi `.venv/bin/python scripts/build_demo_assets.py`. Nếu downloader báo thư mục DeepPCB hiện có thiếu tập phân chia, di chuyển thư mục lỗi sang chỗ khác trước khi tải lại. VisA đối chiếu ảnh và mặt nạ với CSV gốc. |
| Qt không mở được cửa sổ hoặc báo thiếu `xcb` | Với test, đặt `QT_QPA_PLATFORM=offscreen`. Với giao diện desktop, chạy trong phiên đồ họa và dùng `QT_DEBUG_PLUGINS=1 .venv/bin/python -m app.gui.main` để tìm thư viện hệ thống còn thiếu. [Phụ thuộc Qt X11](https://doc.qt.io/qt-6/linux-requirements.html) |
| PLC mô phỏng không mở được cổng | Kiểm tra tiến trình đang nghe bằng `ss -ltn 'sport = :5020'`. Dừng phiên SmartAOI mô phỏng trước rồi chạy lại. Địa chỉ/cổng mặc định nằm trong `configs/app.yaml`. |
| Recipe báo thiếu model hoặc phép kiểm tra trả `REVIEW` | Kiểm tra đường dẫn model/ảnh mẫu trong recipe, thư mục dữ liệu và mã lỗi trong **Lịch sử** hoặc **Nhật ký hệ thống**. Với VisA PCB1, dùng `--fit-patchcore` nếu file model demo còn thiếu. [Hướng dẫn vận hành](USER_GUIDE.md) |

## Xác minh trên clone sạch

Lần đầu xác minh với clone cục bộ ở commit `62bc422` và môi trường ảo mới. Các gói được giải quyết từ cache uv. Dataset sẵn có được liên kết để mỗi lượt kiểm tra không tải lại dữ liệu. Chỉ liên kết `PCBData` của DeepPCB để script dựng thư viện ảnh mẫu bên trong clone. Đây là các lệnh đã chạy.

```bash
repo="/home/hau/Màn hình nền/Quanta/SmartAOI"
scratch=$(mktemp -d /tmp/smartaoi-w6-clean.XXXXXX)
git clone "$repo" "$scratch/SmartAOI"
cd "$scratch/SmartAOI"
git rev-parse --short HEAD
UV_LINK_MODE=hardlink uv venv --python 3.12 --offline
UV_LINK_MODE=hardlink uv pip install --python .venv/bin/python --offline '.[gui,ml,ocr,dev]'
mkdir -p datasets/raw/deeppcb
ln -s "$repo/datasets/raw/deeppcb/PCBData" datasets/raw/deeppcb/PCBData
ln -s "$repo/datasets/raw/visa" datasets/raw/visa
.venv/bin/python scripts/build_demo_assets.py
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -rs
.venv/bin/python -m app.cli demo --line deeppcb --units 5
.venv/bin/python -c 'import sqlite3; db=sqlite3.connect("data/smartaoi.db"); print(db.execute("select simulated, verdict, count(*) from inspections group by simulated, verdict order by verdict").fetchall())'
```

Kết quả môi trường và test trích nguyên văn.

```text
62bc422
Using CPython 3.12.15
Installed 88 packages in 384ms
SKIPPED [1] tests/test_anomaly.py:190: VisA and a saved anomaly artifact are required
SKIPPED [1] tests/test_detection.py:117: The local smoke ONNX or prepared DeepPCB data is absent
313 passed, 2 skipped in 33.81s
```

CLI thoát với mã thành công. Phần JSON có `units=5`, `verdicts={"FAIL":3,"PASS":2}`, `service.processed=5`, `service.system_errors=0`, `service.persist_errors=0` và `plc.timeouts=0`. Truy vấn SQLite in `[(1, 'FAIL', 3), (1, 'PASS', 2)]` với `simulated=1` cho toàn bộ bản ghi. Log của lần chạy đồng thời ghi `SIMULATED PLC stopped with part 5 pending; routed to reject`. Ở thời điểm CLI lấy thống kê PLC, `plc.pass=1`, `plc.fail=3` và `station.handled=4`. Bài chạy xác minh cài đặt, xử lý ảnh và lưu kết quả, còn xác nhận PLC của sản phẩm cuối chưa hoàn tất lúc dừng.

Ảnh chụp HMI và các báo cáo JSON đã có trong commit. Dataset gốc, dữ liệu demo, trọng số PatchCore, ONNX chạy thử và dữ liệu DeepPCB đã chuyển đổi cho YOLO không có sẵn từ Git. Ở commit xác minh ban đầu, các script cài đặt mới và README chỉ có trong bản thay đổi đang soạn.

Sau lượt trên, đã chép các script và README đang soạn vào cùng clone để kiểm tra luồng setup. Lần đầu tạo model PatchCore demo trên CPU. Lần sau tạo một `.venv` mới, dùng lại dataset và kiểm tra mã băm model có sẵn.

```bash
cp -- "$repo/scripts/setup.sh" "$repo/scripts/download_datasets.sh" scripts/
UV_LINK_MODE=hardlink UV_OFFLINE=1 CUDA_VISIBLE_DEVICES="" bash scripts/setup.sh --fit-patchcore
cp -- "$repo/README.md" .
mv -- .venv .venv-manual
model_before=$(sha256sum models/patchcore_visa_pcb1.pt)
UV_LINK_MODE=hardlink UV_OFFLINE=1 CUDA_VISIBLE_DEVICES="" bash scripts/setup.sh --fit-patchcore
test "$model_before" = "$(sha256sum models/patchcore_visa_pcb1.pt)"
printf '%s\n' 'Existing PatchCore SHA-256 unchanged across re-run.'
```

Đầu ra hai lượt setup, theo thứ tự.

```text
Saved demo PatchCore artifact / Đã lưu model PatchCore demo: models/patchcore_visa_pcb1.pt
314 passed, 1 skipped in 27.77s
Setup complete / Đã cài đặt xong.
Creating .venv / Đang tạo .venv.
314 passed, 1 skipped in 34.78s
Setup complete / Đã cài đặt xong.
Existing PatchCore SHA-256 unchanged across re-run.
```

Khi liên kết thêm ONNX và dữ liệu YOLO đã chuẩn bị tại máy, toàn bộ test trên commit này đều chạy.

```bash
ln -s "$repo/models/deeppcb_yolo11n_smoke.onnx" models/deeppcb_yolo11n_smoke.onnx
ln -s "$repo/datasets/processed/deeppcb_yolo" datasets/processed/deeppcb_yolo
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -rs
```

```text
315 passed in 27.34s
```

Các lượt dùng bản PyTorch từ cache mặc định. Đường tải và giải nén ZIP DeepPCB đã được thử với ZIP mẫu tại chỗ và dùng lại dữ liệu ở lượt sau. Chưa kiểm thử cài qua mạng với wheel CPU-only hoặc pip, hay tải đầy đủ dataset qua mạng.

### Xác minh lại sau cập nhật giao tiếp PLC

Đã chạy lại các lệnh clone, cài môi trường, liên kết dữ liệu, dựng demo, chạy test và demo ở trên trong thư mục `"$scratch/SmartAOI-current"` với commit `5fa9bb3`. Hai test bỏ qua có cùng lý do với lần đầu.

```text
5fa9bb3
Using CPython 3.12.15
Installed 88 packages in 352ms
321 passed, 2 skipped in 33.86s
PLC acknowledged result part=5
LINE_STOPPED units=5
```

Lần chạy này có `units=5`, `plc.pass=2`, `plc.fail=3`, `plc.timeouts=0`, `station.handled=5` và `service.processed=5`.

Trong cùng clone, đã dùng model PatchCore vừa tạo ở clone đầu và liên kết thêm các đầu vào cho test ONNX. Sau khi chạy toàn bộ suite, chạy lại demo.

```bash
mkdir -p models
ln -s "$scratch/SmartAOI/models/patchcore_visa_pcb1.pt" models/patchcore_visa_pcb1.pt
ln -s "$repo/models/deeppcb_yolo11n_smoke.onnx" models/deeppcb_yolo11n_smoke.onnx
ln -s "$repo/datasets/processed/deeppcb_yolo" datasets/processed/deeppcb_yolo
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -rs
.venv/bin/python -m app.cli demo --line deeppcb --units 5
```

```text
323 passed in 27.09s
LINE_STOPPED units=5
```

Lượt demo lặp lại có cùng bộ đếm xử lý và kết luận ở trên. Bộ mô phỏng đếm đủ kết quả. Log của lượt lặp thiếu dòng xác nhận cho sản phẩm cuối. Sau khi dọn hai clone, đã kiểm tra các tệp phân tập gốc của DeepPCB và VisA vẫn còn.

```text
Both verification clones removed; source datasets still present.
```
