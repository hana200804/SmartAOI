# Huấn luyện bộ phát hiện lỗi SmartAOI

Mở [notebook Colab](../training/colab/SmartAOI_Train_Colab.ipynb), chọn GPU và runtime dùng Python 3.12. Nếu runtime mặc định đã lên Python 3.13 trở lên, chọn bản 2026.07 trong menu runtime. Notebook kiểm tra phiên bản trước khi cài gói. Repo GitHub riêng tư có thể clone bằng token nhập qua `getpass`, hoặc tải lên ZIP từ checkout có các tệp W5. [Các phiên bản runtime Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

Notebook chuẩn bị dữ liệu, chạy ba cấu hình, xuất ONNX, đánh giá hai backend, đo độ trễ rồi đóng gói run, ONNX và báo cáo để tải xuống hoặc lưu Google Drive. Các ô đã được kiểm tra JSON và cú pháp Python tại máy cục bộ. Phiên Colab đầy đủ sẽ chạy trên GPU của người dùng.

## Huấn luyện trên Kaggle (đã chạy)

Kết quả huấn luyện đầy đủ trong [báo cáo đánh giá](reports/DETECTION_EVAL.md) được chạy bằng kernel Kaggle (GPU Tesla T4, Python 3.13), không dùng notebook Colab. Script kernel là [`training/kaggle/kaggle_train.py`](../training/kaggle/kaggle_train.py). Script chạy tuần tự: tải DeepPCB, chuẩn bị hai giao thức, rồi với mỗi model thì train, xuất ONNX, đánh giá và đo độ trễ. Sau mỗi bước, script đóng gói kết quả vào `/kaggle/working/SmartAOI_training_artifacts.zip`, nên một phiên bị ngắt vẫn giữ được các model đã xong. Một bước lỗi được ghi vào `status.json` và không chặn các bước sau.

```bash
# 1. Đóng gói mã nguồn thành dataset Kaggle riêng tư (không gồm dữ liệu, model, .venv).
git archive --format=zip HEAD -o <thư mục dataset>/smartaoi_code.zip
kaggle datasets create -p <thư mục dataset>            # dataset-metadata.json: id <user>/smartaoi-code
# 2. Đẩy kernel: kernel-metadata.json đặt code_file kaggle_train.py, enable_gpu, enable_internet,
#    dataset_sources gồm <user>/smartaoi-code và mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection.
kaggle kernels push -p <thư mục kernel> --accelerator NvidiaTeslaT4
kaggle kernels status <user>/smartaoi-train
kaggle kernels output <user>/smartaoi-train -p <thư mục tải về>
```

Biến môi trường `SMARTAOI_PROTOCOLS`, `SMARTAOI_MODELS`, `SMARTAOI_SOLDEF` chọn phần cần chạy, ví dụ để chạy lại một bước bị lỗi. Script chỉ lấy mã nguồn từ đúng dataset `smartaoi-code`, dù Kaggle giữ nguyên file zip hay đã giải nén. Script không chạy mã từ dataset khác được gắn vào kernel. Kaggle CLI bản mới đăng nhập bằng `kaggle auth login` (OAuth qua trình duyệt). Token cũ trong `~/.kaggle/kaggle.json` có thể đã hết hạn.

Ba điều đã gặp khi chạy thật:
- Kaggle dùng Python 3.13, ngoài khoảng `requires-python` của dự án. Script không cài dự án dạng gói mà chạy module với `PYTHONPATH` trỏ vào repo. Các ONNX được đánh giá lại trên máy phát triển (Python 3.12) và cho số đo trùng khớp.
- Phiên đầu gặp lỗi GPU `CUDA error: unspecified launch failure` ở epoch 71 của YOLO11s `group_holdout`. Sau lỗi đó, GPU không còn dùng được cho bước SolDef_AI. Hai bước này được chạy lại trong kernel riêng.
- Thời gian từng bước (train, xuất, đánh giá, đo độ trễ) nằm trong [`kernel_status_run1.json`](../benchmarks/reports/kaggle/kernel_status_run1.json). Ví dụ YOLO11n `official` mất 1372,9 giây, YOLO11s `official` mất 1948,1 giây.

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
| `evaluation/reports/deeppcb_data_audit.json`, `evaluation/reports/detection_deeppcb_*.json`, `evaluation/reports/detection_threshold_*.json`, `benchmarks/reports/detector_benchmark_yolo11n_official.json` | Dữ liệu kiểm toán, kết quả đánh giá, quét ngưỡng và benchmark (bản smoke cũ: `detection_deeppcb_smoke.json`, `detector_benchmark.json`) |
| `training/kaggle/kaggle_train.py`, `evaluation/detection_threshold_sweep.py` | Kernel huấn luyện Kaggle; chọn ngưỡng vận hành trên validation |

Cấu hình recipe bật `inspectors.detector` và trỏ `detector_model` tới ONNX. `detector_conf` đặt ngưỡng dự đoán, `detector_tile` bật cắt lát có chồng lấn. Inspector xuất hộp theo pixel ảnh đầu vào và gắn phiên bản từ tên tệp cùng 12 ký tự đầu của SHA-256. Thiếu tệp mô hình khi khởi tạo cho `ModelNotFoundError`. Ảnh sai định dạng, thiếu ảnh mẫu theo FOV hoặc lỗi suy luận trả `ok=False` kèm mã lỗi.

```bash
.venv/bin/python -m pytest -q tests/test_detection.py tests/test_prepare_deeppcb.py
.venv/bin/ruff check training vision/detection benchmarks evaluation/detection_eval.py scripts/{prepare_deeppcb_yolo,prepare_soldef_yolo,download_soldef}.py tests/{test_detection,test_prepare_deeppcb}.py
.venv/bin/ruff format --check training vision/detection benchmarks evaluation/detection_eval.py scripts/{prepare_deeppcb_yolo,prepare_soldef_yolo,download_soldef}.py tests/{test_detection,test_prepare_deeppcb}.py
```

## Vòng học chủ động

Từ thư mục gốc của repo, xuất ảnh gốc từ cơ sở dữ liệu sang một thư mục gán nhãn mới.
`--data` trỏ tới YAML của bộ dữ liệu đã dùng để huấn luyện detector, cung cấp đúng tên và thứ tự lớp.

```bash
BASE_DATA=datasets/processed/deeppcb_yolo/official/data.yaml
LABEL_DIR=data/active_learning/review_batch

.venv/bin/python -m training.active_learning.export \
  --db-url sqlite:///data/smartaoi.db --data "$BASE_DATA" --output "$LABEL_DIR"
labelme "$LABEL_DIR" --flags reviewed --labels "$LABEL_DIR/classes.txt" --validate-label exact
```

Mặc định, lệnh xuất chọn các lượt REVIEW, bao gồm các lượt đã được người vận hành chốt PASS hoặc FAIL,
và cả lượt có phán quyết bị người vận hành thay đổi nếu lịch sử chứa bản ghi đó.
`--verdict` lọc theo phán quyết gốc của máy. Có thể lọc thêm bằng `--recipe`, `--recipe-version`,
`--start` (bao gồm mốc đầu) và `--end` (loại mốc cuối). Hai mốc thời gian dùng ISO và mặc định theo UTC.
`manifest.json` ghi phán quyết gốc, phán quyết mới nhất của người vận hành, phiên bản recipe và model,
trạng thái mô phỏng, SHA-256 ảnh và các mục bị bỏ qua. Nhãn YOLO TXT và LabelMe JSON trong bản xuất là
gợi ý do máy sinh.

Trong LabelMe, xem từng ảnh, sửa hoặc xóa hộp sai, thêm hộp còn thiếu, đánh dấu cờ `reviewed` rồi lưu JSON
cạnh ảnh. Để xác nhận bo tốt, xóa hết hộp và lưu JSON có `shapes: []` với cờ `reviewed`. Giữ nguyên ảnh
gốc và manifest để đối chiếu khi nhập. [Hướng dẫn LabelMe](https://github.com/wkentaro/labelme#usage)

```bash
.venv/bin/python -m training.active_learning.merge \
  --labels "$LABEL_DIR" --base-data "$BASE_DATA" --name deeppcb_yolo_official
```

Lệnh nhập hỗ trợ dataset YOLO dạng thư mục `images/train`, `images/val`, `images/test` (nếu có) dùng ảnh gốc.
Lệnh bỏ qua ảnh xuất từ SmartAOI còn chờ duyệt và từ chối lượt nhập nếu một nhãn đã duyệt có lớp lạ hoặc hộp
nằm ngoài ảnh. Ảnh trùng SHA-256 với ảnh trong các tập hiện có hoặc trong cùng lượt nhập được bỏ qua.
Phiên bản mới ở `datasets/processed/deeppcb_yolo_official_al_<n>/` có `data.yaml` và `merge_summary.json`.
Ảnh mới chỉ vào train. Ảnh và nhãn của val và test được sao chép nguyên nội dung. Dùng `data.yaml` của
phiên bản mới làm `--base-data` cho lượt nhập tiếp theo, hoặc làm `--data` khi chạy lệnh huấn luyện YOLO.
So khớp SHA-256 phát hiện ảnh trùng byte. Các góc chụp khác của cùng một bo hoặc ảnh đã mã hóa lại cần được
kiểm tra riêng trước khi đưa vào tập huấn luyện.

Vòng xử lý đã được triển khai và kiểm thử trên dữ liệu tổng hợp. Chưa có dữ liệu từ dây chuyền thật đi qua
quy trình này, và chưa có kết quả huấn luyện lại được báo cáo.
