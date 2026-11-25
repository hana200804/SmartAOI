# AGENTS.md — luật chung cho mọi agent làm việc trên SmartAOI

SmartAOI là **nguyên mẫu** kiểm tra quang học tự động (AOI) cho PCB/SMT, làm dự án portfolio.
Nguyên tắc: kỹ thuật trung thực — mọi con số phải được đo thật.

## Luật bắt buộc

1. **Không bịa kết quả.** Không hard-code chỉ số; không ghi vào tài liệu con số mà script không in ra.
   Mọi chỉ số trong `docs/` phải ghi rõ script + lệnh đã chạy và file JSON kết quả trong
   `evaluation/reports/` hoặc `benchmarks/reports/`.
2. **Mô phỏng phải được gắn nhãn.** Mọi thứ mô phỏng (PLC, băng tải, camera) phải ghi rõ trên UI, log, DB
   (`simulated=True`). Không tuyên bố đã tích hợp nhà máy thật.
3. **An toàn khi lỗi (fail safe).** Lỗi hệ thống (camera, model, IO, căn chỉnh) KHÔNG BAO GIỜ được ra `PASS`.
4. **Hợp đồng bị khóa.** Không sửa các file sau khi chưa hỏi coordinator (`orca orchestration ask`):
   `core/models.py`, `core/errors.py`, `core/interfaces.py`, `core/recipe.py`,
   `industrial/camera/base.py`, `industrial/plc/register_map.py`. Được *thêm* module mới trong thư mục mình sở hữu.
5. **Quyền sở hữu file.** Chỉ sửa file trong đường dẫn task của bạn liệt kê. Nhiều agent làm việc
   song song trên cùng thư mục. Cần sửa chỗ khác thì hỏi coordinator.
6. **Không git commit, không cài package.** Coordinator sẽ commit. `.venv/` dùng chung; mọi thứ trong
   `pyproject.toml` (torch CUDA, ultralytics, onnxruntime, rapidocr, PySide6, pymodbus, sqlalchemy,
   pyqtgraph, openpyxl, pytest) đã được cài. Thật sự cần package mới thì hỏi coordinator.
7. **Đĩa còn ít (~7 GB).** Không tải file > 1,5 GB. Xóa file nén sau khi giải nén.
   Dataset để ở `datasets/raw/` (git bỏ qua), model sinh ra để ở `models/` (git bỏ qua).
8. **GPU chỉ có RTX 3050 4 GB.** Batch nhỏ; giải phóng VRAM khi xong; không chạy huấn luyện dài
   (huấn luyện đầy đủ người dùng làm trên Colab).
9. **Giấy phép.** Ghi giấy phép của mọi dataset/model/thư viện bạn đưa vào trong
   `docs/DATASETS_AND_LICENSES.md` (thêm một mục; không viết lại mục của người khác).

## Ngôn ngữ

- **Tài liệu Markdown (`docs/`, báo cáo, PROGRESS, ROADMAP): viết bằng tiếng Việt.**
  Ngoại lệ: `README.md` (tiếng Anh cho GitHub, có `README_VI.md` song song).
- Code: tên biến/hàm/class, docstring và comment bằng tiếng Anh chuyên nghiệp.
- Chuỗi hiển thị trên GUI: hỗ trợ cả tiếng Việt và tiếng Anh (mặc định tiếng Việt).

## Lệnh

```bash
.venv/bin/python -m pytest -q                  # toàn bộ test
.venv/bin/python -m pytest -q tests/test_x.py  # một file
.venv/bin/ruff check . && .venv/bin/ruff format --check .
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -m gui   # test GUI không cần màn hình
```

Luôn chạy từ thư mục gốc repo (`SmartAOI/`). Import tuyệt đối từ gốc (`from core.models import Defect`).
`tests/conftest.py` đã thêm thư mục gốc vào `sys.path`.

## Phong cách code

- Python 3.12, type hints đầy đủ, dùng `logging` (không `print` trong thư viện), dataclass/pydantic.
- Module nhỏ, gắn kết; không import GUI ngoài `app/gui/`; không import torch trong `core/`.
- Test: pytest, tất định (seed cố định), nhanh (< 5 s mỗi test) trừ khi gắn `@pytest.mark.slow`
  hoặc `@pytest.mark.data` (cần dataset đã tải; phải `pytest.skip` gọn gàng khi chưa có dữ liệu).
- Ảnh là mảng numpy BGR `uint8` (chuẩn OpenCV). Box là `core.models.BBox` (x, y, w, h)
  theo pixel ảnh gốc.

## Kiến trúc tóm tắt

`industrial.camera` tạo `Frame` → `core.inspection_pipeline` chạy các `Inspector` của recipe
(`vision.golden`, `vision.detection`, `vision.anomaly`, `vision.ocr`) → `core.decision_engine`
biến các `InspectorOutput` thành `PASS/FAIL/REVIEW` theo `Recipe.rules` → `database` lưu
`InspectionResult` → station controller trong `industrial.plc` ghi kết quả vào thanh ghi PLC →
`app.gui` hiển thị. Chi tiết: `docs/ARCHITECTURE.md`.

## Bảng phân công sở hữu

| Mảng | Đường dẫn | Người sở hữu |
|------|-----------|--------------|
| Hợp đồng, pipeline, tích hợp | `core/models.py`, `core/errors.py`, `core/interfaces.py`, `core/recipe.py`, `core/inspection_pipeline.py`, `app/services/` (inspection_service, inspector_factory, app_context, line_runner, annotate), `app/cli.py`, `scripts/build_demo_assets.py`, `tests/test_integration_line.py`, `tests/conftest.py`, `tests/test_pipeline.py` | coordinator (Claude) |
| Golden sample / CV truyền thống | `vision/preprocessing/`, `vision/alignment/`, `vision/golden/`, `evaluation/golden_*`, `tests/test_golden*`, `tests/test_alignment*`, `tests/test_preprocessing*` | Codex W1 |
| Decision, recipe, database, báo cáo | `core/decision_engine.py`, `core/recipe_manager.py`, `core/config.py`, `configs/app.yaml`, `database/`, `configs/recipes/`, `tests/test_config*`, `tests/test_decision*`, `tests/test_recipe*`, `tests/test_database*` | Codex W2 |
| Camera, PLC, simulator | `industrial/` (trừ file bị khóa), `tests/test_camera*`, `tests/test_plc*`, `tests/test_station*` | Codex W3 |
| Anomaly detection | `vision/anomaly/`, `evaluation/anomaly_*`, `scripts/download_visa.py`, `tests/test_anomaly*` | Codex W4 |
| Phát hiện có giám sát & huấn luyện | `vision/detection/`, `training/`, `evaluation/detection_*`, `benchmarks/`, `scripts/prepare_*`, `tests/test_detection*` | Codex W5 (đợt 2) |
| OCR / truy xuất | `vision/ocr/`, `tests/test_ocr*` | Codex W6 (đợt 2) |
| GUI / demo | `app/gui/`, `demo/`, `tests/test_gui*` | đợt 3 (W2) |

Tiến độ ở `PROGRESS.md` (coordinator tổng hợp báo cáo của worker). Kế hoạch ở `ROADMAP.md`.
