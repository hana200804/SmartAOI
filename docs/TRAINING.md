# Huấn luyện bộ phát hiện lỗi SmartAOI

Mở [notebook Colab](../training/colab/SmartAOI_Train_Colab.ipynb), chọn GPU và runtime dùng Python 3.12. Nếu runtime mặc định đã lên Python 3.13 trở lên, chọn bản 2026.07 trong menu runtime. Notebook kiểm tra phiên bản trước khi cài gói. Repo GitHub riêng tư có thể clone bằng token nhập qua `getpass`, hoặc tải lên ZIP từ checkout có các tệp W5. [Các phiên bản runtime Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

Notebook chuẩn bị dữ liệu, chạy ba cấu hình, xuất ONNX, đánh giá hai backend, đo độ trễ rồi đóng gói run, ONNX và báo cáo để tải xuống hoặc lưu Google Drive. Các ô đã được kiểm tra JSON và cú pháp Python tại máy cục bộ. Phiên Colab đầy đủ sẽ chạy trên GPU của người dùng.

## Dữ liệu và giao thức

```bash
.venv/bin/python -m scripts.prepare_deeppcb_yolo
.venv/bin/python -m scripts.prepare_deeppcb_yolo --mode composite
```

`official` giữ tập test của tác giả và lấy khoảng một phần mười trainval làm validation theo nguyên nhóm. Train và validation tách nhóm. Một số nhóm trong test vẫn xuất hiện trong trainval theo cách tác giả chia. Các crop chồng nhau hoặc chứa đường mạch lặp lại có thể làm kết quả tốt hơn khi kiểm tra một thiết kế bo mới. `group_holdout` giữ riêng toàn bộ nhóm cho cả train, val và test. Báo cáo kiểm toán ghi số nhãn mỗi lớp và toàn bộ cặp dHash gần nhau qua các tập. [DeepPCB](https://github.com/tangsanli5201/DeepPCB) · [Kiểm toán trên dữ liệu thật](../evaluation/reports/deeppcb_data_audit.json)

Mặc định `test` dùng ảnh kiểm tra BGR. Thử nghiệm `composite` ghi PNG với ba kênh B/G/R lần lượt là ảnh xám kiểm tra, ảnh xám mẫu và chênh lệch tuyệt đối. Lệnh composite dùng thư mục `datasets/processed/deeppcb_yolo_composite/` riêng. Khi huấn luyện, chỉ định `--data datasets/processed/deeppcb_yolo_composite/<protocol>/data.yaml`. ONNX ghi chế độ đầu vào trong metadata `smartaoi_input_mode`. Inspector tìm mẫu theo `context.fov_id` qua `Recipe.golden_library`, có thể dùng `Recipe.golden_image` làm mặc định. Các cặp DeepPCB đã được căn chỉnh từ nguồn. Ảnh composite ở trạm cần ảnh mẫu tương ứng và cùng hệ tọa độ.

Mỗi split xuất thêm `negatives/<split>/` chứa ảnh mẫu tốt. Đánh giá dùng `negatives/test/` để đo tỷ lệ ảnh mẫu phát sinh ít nhất một dự đoán trên ngưỡng vận hành. Đây là phép đo ở mức detector trên ảnh mẫu DeepPCB, với điều kiện ánh sáng và quy trình của bộ dữ liệu. DeepPCB gồm PCB trần, có cả lỗi bổ sung nhân tạo. [Mô tả dữ liệu DeepPCB](https://github.com/tangsanli5201/DeepPCB#dataset-description)

## Huấn luyện và xuất mô hình

```bash
# Lần chạy ngắn trên máy RTX 3050, dùng tập train chính thức.
nvidia-smi --query-gpu=memory.used --format=csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m training.train_yolo training/configs/deeppcb_yolo11n.yaml \
  --smoke --batch 4 --workers 1 --device 0 --export

# Xuất lại từ checkpoint có sẵn.
.venv/bin/python -m training.train_yolo --weights models/deeppcb_yolo11n_smoke.pt
```

Lần chạy ngắn tại máy có bốn epoch và là kết quả sơ bộ. Phần huấn luyện ghi `runs/detect/deeppcb_yolo11n_smoke/smartaoi_config.json`. Phần xuất được chạy lại độc lập trên cùng `best.pt` sau khi sửa đọc metadata. Artifacts ở `models/deeppcb_yolo11n_smoke.pt` và `models/deeppcb_yolo11n_smoke.onnx`. ONNX có đầu vào tĩnh batch 1, kích thước 640, opset 17 và đã qua `onnxslim`. Các số đo của checkpoint nằm trong [báo cáo đánh giá](reports/DETECTION_EVAL.md) và [báo cáo benchmark](reports/BENCHMARK.md).

Ba cấu hình Colab dùng cùng seed, dữ liệu, optimizer và ngân sách huấn luyện. YOLOv8n là mốc nano thế hệ trước. YOLO11n đo thay đổi kiến trúc ở cùng dòng nano. YOLO11s đo lợi ích của dung lượng lớn hơn. Xếp hạng theo mAP, tỷ lệ bỏ sót và loại oan ở ngưỡng chọn trên validation, rồi đối chiếu P95 và số byte của artifact trên phần cứng đích. Nếu huấn luyện lại theo `group_holdout`, giữ riêng tên run và báo cáo cho giao thức đó. [YOLOv8](https://docs.ultralytics.com/models/yolov8/) · [YOLO11](https://docs.ultralytics.com/models/yolo11/)

Các phép lật, tịnh tiến và thay đổi tỷ lệ nhỏ mô phỏng biến động hình học. Mosaic làm đa dạng bố cục trong quá trình học và được tắt ở cuối. Trên ảnh quét nhị phân, thay đổi màu ít có ý nghĩa. Ở chế độ composite, mỗi kênh mang một tín hiệu riêng, nên cấu hình cũng tắt HSV. Không thêm phối cảnh để giữ hình dạng vết lỗi và đường mạch gần ảnh quét gốc.

## SolDef_AI

```bash
.venv/bin/python -m scripts.download_soldef
.venv/bin/python -m scripts.prepare_soldef_yolo
.venv/bin/python -m training.train_yolo training/configs/deeppcb_yolo11n.yaml \
  --data datasets/processed/soldef_yolo/data.yaml --name soldef_yolo11n --device 0 --export
.venv/bin/python -m evaluation.detection_eval \
  --data datasets/processed/soldef_yolo/data.yaml \
  --onnx models/soldef_yolo11n.onnx --pt models/soldef_yolo11n.pt --pt-device 0 \
  --output evaluation/reports/detection_soldef_yolo11n.json
```

`scripts.download_soldef` đọc `KAGGLE_USERNAME` và `KAGGLE_KEY` hoặc `kaggle.json` trong `KAGGLE_CONFIG_DIR`. Nó chỉ tải ZIP khi xác định được kích thước trong giới hạn và dung lượng trống đủ cho cả tải lẫn giải nén. Thử tải ẩn danh bằng `curl -sIL` và bằng script tại máy đều cho HTTP 404. Dữ liệu gốc và tải có xác thực chưa được kiểm chứng. [Mục Kaggle](https://www.kaggle.com/datasets/mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection)

Converter gom polygon hoặc hình chữ nhật LabelMe thành bbox và giữ nguyên tên lớp, kể cả nhãn mẫu tốt nếu nguồn có. Khi có `board_id`, `pcb_id` hoặc `--group-regex` cung cấp mã bo từ đường dẫn, các góc nhìn cùng bo vào chung split. Nếu thiếu mã bo, báo cáo gắn nhãn `soldef_image_split`, với khả năng ảnh các góc của cùng một bo rơi vào nhiều tập. Converter đã được kiểm thử trên fixture viết tay và **chưa kiểm chứng trên dữ liệu thật**. Nhãn mẫu tốt cần quy tắc riêng trước khi dùng với decision engine của trạm. [Bài báo SolDef_AI](https://doi.org/10.3390/jmmp8030117)

Khi đọc JSON SolDef_AI, AP đo tất cả lớp được khai báo. Các trường `operating.image_level` hiện đếm ảnh có bất kỳ nhãn nào, bao gồm nhãn mối hàn đạt. Chỉ diễn giải chúng ở mức tìm thấy đối tượng đã gán nhãn. Tỷ lệ loại oan cần một tập ảnh tốt riêng trong `negatives/test/`.

## Điểm tích hợp và tệp

| Tệp | API hoặc vai trò |
|---|---|
| `scripts/prepare_deeppcb_yolo.py`, `scripts/prepare_soldef_yolo.py`, `scripts/download_soldef.py` | Chuẩn bị dữ liệu, seed chia tập, kiểm toán nhãn và ảnh gần trùng |
| `training/train_yolo.py`, `training/configs/`, `training/colab/` | CLI huấn luyện, cấu hình so sánh và notebook |
| `vision/detection/yolo_onnx.py` | `YoloOnnxDetector(model_path, imgsz=640, conf=0.25, iou=0.5, providers=None)` và `predict(image) -> list[Detection]` |
| `vision/detection/inspector.py` | `DetectorInspector.from_recipe(recipe, root) -> DetectorInspector`, `inspect(image, context) -> InspectorOutput` |
| `vision/detection/classes.py`, `vision/detection/tiling.py` | `make_composite(image, golden)`, `predict_tiled(detector, image, tile, overlap=0.25)` |
| `training/torch_comparison.py`, `evaluation/detection_eval.py`, `benchmarks/bench_detector.py` | So sánh offline với PyTorch, chạy đánh giá và benchmark |
| `tests/test_detection.py`, `tests/test_prepare_deeppcb.py` | Kiểm thử adapter, phép ghép hộp, nhãn, split và ONNX smoke |
| `evaluation/reports/deeppcb_data_audit.json`, `evaluation/reports/detection_deeppcb_smoke.json`, `benchmarks/reports/detector_benchmark.json` | Dữ liệu kiểm toán, kết quả đánh giá và benchmark có thể tái lập |

Cấu hình recipe bật `inspectors.detector` và trỏ `detector_model` tới ONNX. `detector_conf` đặt ngưỡng dự đoán, `detector_tile` bật cắt lát có chồng lấn. Inspector xuất hộp theo pixel ảnh đầu vào và gắn phiên bản từ tên tệp cùng 12 ký tự đầu của SHA-256. Thiếu tệp mô hình khi khởi tạo cho `ModelNotFoundError`. Ảnh sai định dạng, thiếu ảnh mẫu theo FOV hoặc lỗi suy luận trả `ok=False` kèm mã lỗi.

```bash
.venv/bin/python -m pytest -q tests/test_detection.py tests/test_prepare_deeppcb.py
.venv/bin/ruff check training vision/detection benchmarks evaluation/detection_eval.py scripts/{prepare_deeppcb_yolo,prepare_soldef_yolo,download_soldef}.py tests/{test_detection,test_prepare_deeppcb}.py
.venv/bin/ruff format --check training vision/detection benchmarks evaluation/detection_eval.py scripts/{prepare_deeppcb_yolo,prepare_soldef_yolo,download_soldef}.py tests/{test_detection,test_prepare_deeppcb}.py
```
