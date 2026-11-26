# Benchmark SmartAOI

## Detector YOLO11n

**Số đo của checkpoint huấn luyện cục bộ ngắn, 4 epoch (đã được thay thế).** Số đo của model huấn luyện đầy đủ (YOLO11n `official`) nằm ở mục độ trễ của [DETECTION_EVAL.md](DETECTION_EVAL.md) và [`detector_benchmark_yolo11n_official.json`](../../benchmarks/reports/detector_benchmark_yolo11n_official.json). Phần dưới giữ lại để đối chiếu. Dữ liệu là DeepPCB `official`, đầu vào `test`. Máy đo dùng Intel Core i5-11400H và NVIDIA GeForce RTX 3050 Laptop GPU. [JSON benchmark](../../benchmarks/reports/detector_benchmark.json) · [Đánh giá checkpoint](DETECTION_EVAL.md)

### Cách đo

```bash
nvidia-smi --query-gpu=memory.used --format=csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m benchmarks.bench_detector \
  --pt models/deeppcb_yolo11n_smoke.pt \
  --onnx models/deeppcb_yolo11n_smoke.onnx \
  --data datasets/processed/deeppcb_yolo/official/data.yaml --int8
```

Mỗi cấu hình chạy ở một tiến trình riêng, batch 1, 20 lượt khởi động và 200 lượt đo. Ảnh đầu vào là 16 crop test lấy theo seed 1234 rồi phát lại theo vòng. Độ trễ gồm letterbox, tạo tensor RGB, suy luận và hậu xử lý dùng chung. Phần suy luận CUDA gồm truyền đầu vào lên GPU và lấy dữ liệu về CPU. Benchmark dùng hai luồng cho backend CPU, một luồng cho OpenCV, confidence 0,25 và NMS IoU 0,50. Thời gian giải mã ảnh, xem ảnh mẫu, chạy decision engine và ghi kết quả nằm ngoài phép đo. [Thiết lập và danh sách ảnh](../../benchmarks/reports/detector_benchmark.json)

### Độ trễ

Các độ trễ trong bảng tính bằng ms mỗi ảnh. Tiền xử lý, suy luận và hậu xử lý là trung bình từng giai đoạn. FPS được tính từ độ trễ tổng trung bình. [Các phân vị theo giai đoạn](../../benchmarks/reports/detector_benchmark.json)

| Input (px) | Backend | Trung bình | P50 | P95 | P99 | FPS | Tiền xử lý | Suy luận | Hậu xử lý |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | PyTorch CPU FP32 | 109,32 | 103,23 | 159,21 | 171,95 | 9,15 | 2,29 | 106,31 | 0,72 |
| 640 | ONNX CPU FP32 | 62,68 | 58,98 | 82,39 | 101,38 | 15,95 | 2,00 | 59,86 | 0,83 |
| 640 | PyTorch CUDA FP32 | 9,84 | 9,38 | 13,72 | 17,27 | 101,64 | 1,70 | 7,49 | 0,65 |
| 640 | PyTorch CUDA FP16 | 11,86 | 11,09 | 17,20 | 21,21 | 84,29 | 1,99 | 9,16 | 0,72 |
| 640 | ONNX CPU INT8 động | 96,87 | 93,30 | 135,91 | 154,78 | 10,32 | 2,12 | 93,93 | 0,82 |
| 512 | PyTorch CPU FP32 | 74,63 | 70,18 | 103,86 | 145,42 | 13,40 | 1,82 | 72,17 | 0,64 |
| 512 | ONNX CPU FP32 | 46,67 | 44,55 | 64,64 | 75,88 | 21,43 | 2,25 | 43,65 | 0,77 |
| 512 | PyTorch CUDA FP32 | 9,91 | 8,97 | 15,44 | 20,23 | 100,87 | 1,76 | 7,59 | 0,56 |
| 512 | PyTorch CUDA FP16 | 9,14 | 8,80 | 11,74 | 14,11 | 109,39 | 1,54 | 7,08 | 0,52 |
| 512 | ONNX CPU INT8 động | 49,65 | 48,50 | 59,79 | 77,98 | 20,14 | 1,73 | 47,32 | 0,61 |
| 416 | PyTorch CPU FP32 | 37,68 | 37,08 | 42,87 | 49,21 | 26,54 | 0,97 | 36,27 | 0,44 |
| 416 | ONNX CPU FP32 | 22,12 | 21,87 | 23,72 | 26,11 | 45,21 | 1,06 | 20,57 | 0,49 |
| 416 | PyTorch CUDA FP32 | 6,63 | 6,53 | 7,68 | 8,40 | 150,90 | 0,90 | 5,33 | 0,40 |
| 416 | PyTorch CUDA FP16 | 6,99 | 6,94 | 8,04 | 9,15 | 142,97 | 0,87 | 5,72 | 0,40 |
| 416 | ONNX CPU INT8 động | 27,03 | 26,69 | 30,18 | 37,05 | 37,00 | 0,95 | 25,62 | 0,46 |

### Khởi tạo và bộ nhớ

Khởi tạo đo thời gian tạo detector sau khi nhập thư viện, gồm tải trọng số hoặc tạo phiên ONNX. RSS là đỉnh của tiến trình đo, gồm thư viện và ảnh nạp sẵn. VRAM là đỉnh cấp phát và đỉnh giữ chỗ do bộ cấp phát PyTorch ghi nhận, gồm cả warmup. Kích thước PyTorch là số byte của cùng một checkpoint, kể cả khi chạy FP16. [Số byte thô trong JSON](../../benchmarks/reports/detector_benchmark.json)

| Input (px) | Backend | Khởi tạo (ms) | RSS đỉnh (MiB) | VRAM cấp phát (MiB) | VRAM giữ chỗ (MiB) | Tệp (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 640 | PyTorch CPU FP32 | 117,22 | 687,59 | — | — | 5,27 |
| 640 | ONNX CPU FP32 | 50,68 | 310,93 | — | — | 10,17 |
| 640 | PyTorch CUDA FP32 | 225,86 | 1219,76 | 53,22 | 88,00 | 5,27 |
| 640 | PyTorch CUDA FP16 | 190,16 | 1419,41 | 42,63 | 66,00 | 5,27 |
| 640 | ONNX CPU INT8 động | 99,57 | 310,93 | — | — | 2,89 |
| 512 | PyTorch CPU FP32 | 94,90 | 669,07 | — | — | 5,27 |
| 512 | ONNX CPU FP32 | 45,66 | 310,93 | — | — | 10,12 |
| 512 | PyTorch CUDA FP32 | 212,91 | 1223,06 | 48,91 | 68,00 | 5,27 |
| 512 | PyTorch CUDA FP16 | 239,00 | 1426,86 | 40,48 | 64,00 | 5,27 |
| 512 | ONNX CPU INT8 động | 119,26 | 310,93 | — | — | 2,83 |
| 416 | PyTorch CPU FP32 | 68,22 | 656,21 | — | — | 5,27 |
| 416 | ONNX CPU FP32 | 36,99 | 310,93 | — | — | 10,08 |
| 416 | PyTorch CUDA FP32 | 206,19 | 1224,92 | 46,46 | 70,00 | 5,27 |
| 416 | PyTorch CUDA FP16 | 159,92 | 1418,63 | 39,25 | 64,00 | 5,27 |
| 416 | ONNX CPU INT8 động | 55,92 | 310,93 | — | — | 2,80 |

### Độ chính xác sau lượng tử hóa

Mỗi kích thước dùng cùng 100 ảnh test, lấy bằng seed của benchmark, để tính AP trên ONNX FP32 và động INT8 với trọng số QUInt8. Cột Δ tính bằng điểm phần trăm, INT8 trừ FP32. Các mô hình ONNX dùng đầu vào tĩnh theo đúng kích thước trong bảng. [AP từng lớp và danh sách ảnh](../../benchmarks/reports/detector_benchmark.json)

| Input (px) | FP32 mAP@50 | FP32 mAP@50:95 | INT8 mAP@50 | INT8 mAP@50:95 | Δ mAP@50 | Δ mAP@50:95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0,8739 | 0,6301 | 0,8682 | 0,6171 | −0,57 | −1,30 |
| 512 | 0,8118 | 0,4894 | 0,8147 | 0,5020 | +0,29 | +1,26 |
| 416 | 0,6086 | 0,1882 | 0,6222 | 0,1967 | +1,36 | +0,85 |

### Cấu hình cho nguyên mẫu

Dùng **ONNX Runtime CPU FP32 ở 640 px** cho nguyên mẫu DeepPCB. P95 là **82,39 ms**, trong khi PyTorch CPU FP32 đạt 159,21 ms và ONNX CPU INT8 động đạt 135,91 ms ở cùng kích thước. Lượng tử hóa động ở 640 làm mAP@50:95 giảm 1,30 điểm phần trăm trên mẫu 100 ảnh.

Giảm đầu vào FP32 xuống 512 hoặc 416 hạ P95 xuống 64,64 và 23,72 ms. Trên cùng 100 ảnh, mAP@50:95 tương ứng là 0,4894 và 0,1882, so với 0,6301 ở 640. Mức giảm AP đi kèm khi thu nhỏ đầu vào với checkpoint hiện tại. Phép đo thời gian và độ chính xác dùng crop DeepPCB. Tỷ lệ loại oan ở ngưỡng 0,25 được trình bày trong báo cáo đánh giá và vẫn là hạn chế của checkpoint. [JSON benchmark](../../benchmarks/reports/detector_benchmark.json) · [Báo cáo đánh giá](DETECTION_EVAL.md)

## Chạy bền dây chuyền mô phỏng

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m benchmarks.soak_line --line deeppcb --minutes 10
.venv/bin/python -m benchmarks.soak_line --line visa --minutes 10 --require-cuda --no-images
.venv/bin/python -m benchmarks.soak_line --line deeppcb --minutes 5 --faults 0.05
```

Mỗi lệnh mở `LineRunner` với camera đọc manifest demo, PLC Modbus TCP loopback, SQLite và thư mục ảnh tạm. DeepPCB chạy Golden Sample trên CPU và giữ cấu hình xuất ảnh của demo. VisA PCB1 chạy PatchCore trên GPU, giữ ghi DB và tắt xuất ảnh để giới hạn dung lượng đĩa. Lỗi camera của phiên DeepPCB thử lỗi được tạo từ seed cố định, chia đều xác suất cấu hình cho timeout và ảnh hỏng. Chu kỳ cấp bo, khoảng lấy mẫu và thiết lập lưu ảnh nằm trong `settings`. [DeepPCB](../../benchmarks/reports/soak_deeppcb_10m.json) · [VisA](../../benchmarks/reports/soak_visa_10m.json) · [DeepPCB có lỗi](../../benchmarks/reports/soak_deeppcb_5m.json)

Camera mô phỏng ném ngoại lệ ngay tại `grab` khi kích hoạt lỗi. Thử nghiệm kiểm tra đường ghi nhận lỗi và phân luồng của station. Thời gian chờ của camera vật lý khi mất kết nối cần được đo riêng. [Mã nguồn camera mô phỏng](../../industrial/camera/sim_source.py)

Script lấy mẫu sau khi nạp recipe và warmup inspector. P50, P95 và P99 của service dùng cửa sổ trượt từ lúc vào hàng đợi đến khi xử lý xong và ghi kết quả. Hồi quy tuyến tính dùng RSS và bộ nhớ CUDA cấp phát của tiến trình theo thời gian thực, với hệ số tính trên cả phiên và sau phút đầu. Độ trôi P95 báo chênh lệch giữa hai trung vị của nhóm mẫu đầu và cuối, mỗi nhóm lấy một phần năm mẫu hợp lệ. Cuối phiên, simulator tạm ngừng cấp bo ở callback của part đang xử lý. Script chờ PLC nhận và xác nhận kết quả trước khi chốt số đếm, rồi đối chiếu từng part ID trong DB với dãy PLC đã phát. Các khóa chính là `samples`, `analysis`, `shutdown` và `reconciliation`. [DeepPCB](../../benchmarks/reports/soak_deeppcb_10m.json) · [VisA](../../benchmarks/reports/soak_visa_10m.json) · [DeepPCB có lỗi](../../benchmarks/reports/soak_deeppcb_5m.json)

Ba phiên cấp bo theo chu kỳ cấu hình 0,80 s và lấy mẫu mỗi 5 s. Bảng dùng số đếm sau khi chờ hết handshake. Để dừng tại ranh giới giữa hai bo, lượt cuối có thể được chốt ngay sau mốc kết thúc lấy mẫu. [`settings` và `shutdown`](../../benchmarks/reports/soak_deeppcb_10m.json)

| Phiên | PLC phát / có kết quả / station / DB | PASS / FAIL / REVIEW | Timeout / alarm PLC | Queue lớn nhất lấy mẫu / job bị từ chối |
| --- | ---: | ---: | ---: | ---: |
| DeepPCB 10 phút | 745 / 745 / 745 / 745 | 471 / 256 / 18 | 0 / 0 | 0 / 0 |
| VisA PCB1 10 phút | 744 / 744 / 744 / 744 | 363 / 342 / 39 | 0 / 0 | 0 / 0 |
| DeepPCB 5 phút, tiêm lỗi | 372 / 372 / 372 / 372 | 219 / 121 / 32 | 0 / 0 | 0 / 0 |

Không có part ID thiếu hoặc trùng trong DB. Phân bố verdict ở PLC và DB khớp trong cả ba phiên. DeepPCB không tiêm lỗi có 18 lượt REVIEW do mã căn chỉnh `30`. Phiên tiêm lỗi ghi 23/372 lỗi camera mô phỏng, gồm 10 timeout camera và 13 ảnh hỏng, cùng 9 lỗi căn chỉnh. DB ghi 0 lượt PASS kèm mã lỗi. [`reconciliation` DeepPCB](../../benchmarks/reports/soak_deeppcb_10m.json) · [VisA](../../benchmarks/reports/soak_visa_10m.json) · [DeepPCB tiêm lỗi](../../benchmarks/reports/soak_deeppcb_5m.json)

| Phiên | RSS đầu / đỉnh mẫu / cuối (MB) | Dốc RSS cả phiên / sau phút đầu (MB/phút) | P50 / P95 / P99 service mẫu cuối (ms) | Chênh P95 cuối–đầu (ms) | Số luồng đo được |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepPCB 10 phút | 104,1 / 197,5 / 155,9 | −1,61 / −0,75 | 123,80 / 215,54 / 317,41 | +0,34 | 4–16 |
| VisA PCB1 10 phút | 1473,3 / 1535,3 / 1535,3 | +0,57 / +0,13 | 35,11 / 43,50 / 47,41 | −0,38 | 8–20 |
| DeepPCB 5 phút, tiêm lỗi | 103,9 / 204,8 / 199,8 | +3,53 / +0,35 | 110,77 / 164,96 / 263,30 | +18,02 | 4–16 |

VisA cấp phát CUDA 154,16 MB ở đầu và cuối, với đỉnh lấy mẫu 164,38 MB và dốc sau phút đầu +0,012 MB/phút. CUDA giữ chỗ 278,92 MB xuyên suốt các mẫu. RSS tăng nhiều nhất trong lúc bắt đầu xử lý ảnh. Các phiên ngắn chưa cho thấy tăng bộ nhớ kéo dài rõ rệt. P95 của phiên tiêm lỗi tăng trong chính phiên đó. Mỗi điều kiện chỉ chạy một lượt, nên dữ liệu chưa đủ để quy nguyên nhân cho lỗi camera. [`analysis` DeepPCB](../../benchmarks/reports/soak_deeppcb_10m.json) · [VisA](../../benchmarks/reports/soak_visa_10m.json) · [DeepPCB tiêm lỗi](../../benchmarks/reports/soak_deeppcb_5m.json)

Đồ thị theo thời gian [DeepPCB](assets/soak_deeppcb_10m.png) · [VisA PCB1](assets/soak_visa_10m.png) · [DeepPCB tiêm lỗi](assets/soak_deeppcb_5m.png).

## Độ trễ đầu-cuối của dây chuyền mô phỏng

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m benchmarks.e2e_latency --samples 30 --warmup-units 5
```

Benchmark dùng batch 1, chạy từng trường hợp trong một tiến trình mới và giữ cấu hình lưu ảnh của demo. Hai trường hợp đầu dùng recipe chính thức. Trường hợp `deeppcb_extended` bật thêm detector ONNX smoke và OCR trong bản recipe chỉ tồn tại trong bộ nhớ. OCR chạy trên crop bo của DeepPCB, nên phép đo phản ánh thời gian xử lý ảnh tại đây. [Cấu hình, kích thước ảnh và phiên bản inspector trong JSON](../../benchmarks/reports/e2e_latency.json)

Script đo riêng đọc ảnh, bàn giao từ camera đến lúc gọi service, chờ vào pipeline, từng inspector, lưu tệp ảnh và ghi SQLite. Độ trễ ứng dụng đo từ bắt đầu đọc ảnh đến khi kết quả đã lưu được trả về station. Độ trễ PLC đo từ simulator phát trigger đến khi simulator nhận kết quả, tính cả lịch polling Modbus. Các phân vị được tính riêng trên từng bộ mẫu, nên cộng các P95 không cho ra P95 tổng. [`cases.*.rows` và `cases.*.summary`](../../benchmarks/reports/e2e_latency.json)

Khởi động nguội và ấm đều gồm tạo `AppContext`, nạp recipe, tạo inspector, warmup và khởi động service. Phép đo nguội bắt đầu trong tiến trình mới sau khi import các module benchmark. Phép đo ấm lặp lại trong cùng tiến trình trên cùng SQLite tạm sau khi đóng context đầu, nên cache trong tiến trình như RapidOCR vẫn có thể được tái sử dụng. Hai phép đo dùng một lượt mỗi trường hợp, giữ cache tệp của hệ điều hành. [`cases.*.startup_ms`](../../benchmarks/reports/e2e_latency.json)

Máy đo dùng Intel Core i5-11400H và NVIDIA GeForce RTX 3050 Laptop GPU. PatchCore chạy trên CUDA. Golden, OCR và detector ONNX chạy trên CPU, với `CPUExecutionProvider` cho detector. Mỗi trường hợp giữ 30 lượt đo sau 5 lượt chạy làm nóng. [`environment`, `cases.*.cuda`, `cases.*.inspectors` và `cases.*.settings`](../../benchmarks/reports/e2e_latency.json)

| Trường hợp | Ứng dụng P50 / P95 / P99 (ms) | Ứng dụng < 100 ms | Trigger → PLC nhận P50 / P95 / P99 (ms) | Trigger → PLC nhận < 100 ms |
| --- | ---: | ---: | ---: | ---: |
| DeepPCB · Golden | 110,58 / 152,33 / 155,68 | 8/30 | 164,83 / 207,31 / 215,06 | 0/30 |
| VisA PCB1 · PatchCore CUDA | 106,10 / 134,03 / 134,35 | 15/30 | 170,18 / 206,60 / 213,95 | 0/30 |
| DeepPCB · Golden + ONNX + OCR | 473,75 / 527,73 / 556,00 | 0/30 | 529,73 / 603,58 / 623,19 | 0/30 |

Thời gian các giai đoạn dùng cặp P50 / P95 tính bằng ms. Lưu tệp ảnh gồm mã hóa PNG và ghi tệp. Ghi SQLite gồm transaction lưu kết quả kiểm tra. [`cases.*.summary.ms`](../../benchmarks/reports/e2e_latency.json)

| Trường hợp | Đọc ảnh | Bàn giao | Chờ vào pipeline | Kiểm tra và quyết định | Lưu tệp ảnh | Ghi SQLite | Service đến kết quả |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepPCB · Golden | 3,74 / 6,63 | 0,035 / 0,041 | 0,103 / 0,132 | 94,35 / 123,92 | 8,19 / 12,52 | 3,31 / 15,70 | 106,29 / 148,16 |
| VisA PCB1 · PatchCore CUDA | 4,85 / 5,30 | 0,043 / 0,051 | 0,117 / 0,155 | 31,70 / 32,57 | 61,55 / 85,99 | 3,15 / 11,29 | 101,26 / 129,17 |
| DeepPCB · Golden + ONNX + OCR | 3,92 / 6,50 | 0,036 / 0,049 | 0,102 / 0,123 | 451,03 / 496,30 | 9,68 / 21,52 | 10,94 / 15,69 | 469,12 / 521,76 |

Thời gian riêng của inspector lấy từ `InspectorOutput.elapsed_ms`. [`cases.*.summary.inspector_ms`](../../benchmarks/reports/e2e_latency.json)

| Trường hợp | Inspector | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | ---: | ---: | ---: |
| DeepPCB · Golden | golden | 94,28 | 123,83 | 127,33 |
| VisA PCB1 · PatchCore CUDA | anomaly | 31,61 | 32,49 | 33,10 |
| DeepPCB · Golden + ONNX + OCR | detector | 41,74 | 44,89 | 47,69 |
| DeepPCB · Golden + ONNX + OCR | golden | 88,16 | 109,42 | 112,93 |
| DeepPCB · Golden + ONNX + OCR | ocr | 316,67 | 368,58 | 402,64 |

Khởi động ghi theo cặp nguội / ấm, tính bằng ms. Tổng bao gồm các bước tạo inspector và khởi động service bên cạnh các giai đoạn được liệt kê. [`cases.*.startup_ms`](../../benchmarks/reports/e2e_latency.json)

| Trường hợp | AppContext | Đọc recipe | Warmup inspector | Tổng |
| --- | ---: | ---: | ---: | ---: |
| DeepPCB · Golden | 31,23 / 1,82 | 1,26 / 1,38 | 0,0010 / 0,0015 | 44,46 / 6,93 |
| VisA PCB1 · PatchCore CUDA | 16,96 / 1,81 | 0,80 / 0,75 | 241,60 / 21,99 | 2934,46 / 758,26 |
| DeepPCB · Golden + ONNX + OCR | 21,61 / 1,90 | 1,22 / 1,31 | 225,88 / 107,77 | 320,73 / 152,04 |

### Mục tiêu dưới 100 ms mỗi bo

Trên máy đo này, cả ba trường hợp đều vượt 100 ms tại P95 của ứng dụng và P95 từ trigger đến PLC nhận kết quả. Không lượt đo nào đạt dưới 100 ms trên toàn bộ handshake. VisA có P95 PatchCore 32,49 ms và lưu tệp ảnh có P95 85,99 ms. Trong biến thể DeepPCB mở rộng, OCR toàn crop có P95 368,58 ms. Các kết quả trên mô tả camera tệp và PLC loopback. Mục tiêu trên camera, PLC và phần cứng đích vẫn cần phép đo riêng. [`target_ms_strict` và `cases.*.summary`](../../benchmarks/reports/e2e_latency.json)
