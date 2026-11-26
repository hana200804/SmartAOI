# Benchmark detector YOLO11n

**Số đo của checkpoint huấn luyện cục bộ ngắn, 4 epoch.** Dữ liệu là DeepPCB `official`, đầu vào `test`. Máy đo dùng Intel Core i5-11400H và NVIDIA GeForce RTX 3050 Laptop GPU. [JSON benchmark](../../benchmarks/reports/detector_benchmark.json) · [Đánh giá checkpoint](DETECTION_EVAL.md)

## Cách đo

```bash
nvidia-smi --query-gpu=memory.used --format=csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m benchmarks.bench_detector \
  --pt models/deeppcb_yolo11n_smoke.pt \
  --onnx models/deeppcb_yolo11n_smoke.onnx \
  --data datasets/processed/deeppcb_yolo/official/data.yaml --int8
```

Mỗi cấu hình chạy ở một tiến trình riêng, batch 1, 20 lượt khởi động và 200 lượt đo. Ảnh đầu vào là 16 crop test lấy theo seed 1234 rồi phát lại theo vòng. Độ trễ gồm letterbox, tạo tensor RGB, suy luận và hậu xử lý dùng chung. Phần suy luận CUDA gồm truyền đầu vào lên GPU và lấy dữ liệu về CPU. Benchmark dùng hai luồng cho backend CPU, một luồng cho OpenCV, confidence 0,25 và NMS IoU 0,50. Thời gian giải mã ảnh, xem ảnh mẫu, chạy decision engine và ghi kết quả nằm ngoài phép đo. [Thiết lập và danh sách ảnh](../../benchmarks/reports/detector_benchmark.json)

## Độ trễ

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

## Khởi tạo và bộ nhớ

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

## Độ chính xác sau lượng tử hóa

Mỗi kích thước dùng cùng 100 ảnh test, lấy bằng seed của benchmark, để tính AP trên ONNX FP32 và động INT8 với trọng số QUInt8. Cột Δ tính bằng điểm phần trăm, INT8 trừ FP32. Các mô hình ONNX dùng đầu vào tĩnh theo đúng kích thước trong bảng. [AP từng lớp và danh sách ảnh](../../benchmarks/reports/detector_benchmark.json)

| Input (px) | FP32 mAP@50 | FP32 mAP@50:95 | INT8 mAP@50 | INT8 mAP@50:95 | Δ mAP@50 | Δ mAP@50:95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0,8739 | 0,6301 | 0,8682 | 0,6171 | −0,57 | −1,30 |
| 512 | 0,8118 | 0,4894 | 0,8147 | 0,5020 | +0,29 | +1,26 |
| 416 | 0,6086 | 0,1882 | 0,6222 | 0,1967 | +1,36 | +0,85 |

## Cấu hình cho nguyên mẫu

Dùng **ONNX Runtime CPU FP32 ở 640 px** cho nguyên mẫu DeepPCB. P95 là **82,39 ms**, trong khi PyTorch CPU FP32 đạt 159,21 ms và ONNX CPU INT8 động đạt 135,91 ms ở cùng kích thước. Lượng tử hóa động ở 640 làm mAP@50:95 giảm 1,30 điểm phần trăm trên mẫu 100 ảnh.

Giảm đầu vào FP32 xuống 512 hoặc 416 hạ P95 xuống 64,64 và 23,72 ms. Trên cùng 100 ảnh, mAP@50:95 tương ứng là 0,4894 và 0,1882, so với 0,6301 ở 640. Mức giảm AP đi kèm khi thu nhỏ đầu vào với checkpoint hiện tại. Phép đo thời gian và độ chính xác dùng crop DeepPCB. Tỷ lệ loại oan ở ngưỡng 0,25 được trình bày trong báo cáo đánh giá và vẫn là hạn chế của checkpoint. [JSON benchmark](../../benchmarks/reports/detector_benchmark.json) · [Báo cáo đánh giá](DETECTION_EVAL.md)
