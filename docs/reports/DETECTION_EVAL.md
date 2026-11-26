# Đánh giá detector YOLO trên DeepPCB

Kết quả từ lần **huấn luyện đầy đủ 120 epoch trên Kaggle** (GPU Tesla T4, Python 3.13, ultralytics 8.4.218, ảnh 640, batch 8, seed 1234). Huấn luyện ba model YOLO11n, YOLOv8n, YOLO11s với giao thức `official` và YOLO11n, YOLOv8n với giao thức `group_holdout`. Cả 5 model được đánh giá lại bằng ONNX trên máy phát triển (Python 3.12, CPU) và cho số đo **trùng khớp hoàn toàn** với lần chạy trên Kaggle. [Cách huấn luyện](../TRAINING.md) · [Trạng thái từng bước của kernel](../../benchmarks/reports/kaggle/kernel_status_run1.json)

<!-- RERUN -->

## Kiểm toán dữ liệu

```bash
.venv/bin/python -m scripts.prepare_deeppcb_yolo
```

Số trong các cột lớp là số hộp nhãn. Mỗi ảnh kiểm tra có một ảnh mẫu tương ứng. Script kiểm tra hộp nằm trong ảnh, diện tích dương và ID lớp hợp lệ. [JSON kiểm toán](../../evaluation/reports/deeppcb_data_audit.json)

| Giao thức | Tập | Ảnh kiểm tra | Mẫu tốt | open | short | mousebite | spur | spurious_copper | pin_hole | Nhãn không hợp lệ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `official` | train | 900 | 900 | 1198 | 957 | 1280 | 1061 | 927 | 925 | 0 |
| `official` | val | 100 | 100 | 85 | 71 | 99 | 81 | 83 | 106 | 0 |
| `official` | test | 500 | 500 | 659 | 478 | 586 | 483 | 464 | 470 | 0 |
| `group_holdout` | train | 1080 | 1080 | 1415 | 1129 | 1418 | 1163 | 1077 | 1077 | 0 |
| `group_holdout` | val | 120 | 120 | 138 | 95 | 103 | 117 | 95 | 112 | 0 |
| `group_holdout` | test | 300 | 300 | 389 | 282 | 444 | 345 | 302 | 312 | 0 |

| Giao thức | Nhóm chung train/val | train/test | val/test | Cặp dHash gần train/val | train/test | val/test |
|---|---:|---:|---:|---:|---:|---:|
| `official` | 0 | 6 | 1 | 40 | 24 | 0 |
| `group_holdout` | 0 | 0 | 0 | 0 | 1 | 0 |

Script tính dHash 64 bit cho tất cả ảnh kiểm tra và đếm các cặp khác tập có khoảng cách Hamming ≤ 4. Kết quả đánh dấu ảnh cần xem lại. Các crop chồng nhau hoặc đường mạch lặp lại có thể cho detector thấy bố cục tương tự trong lúc học và lúc test. `group_holdout` giữ riêng nguyên nhóm và vẫn còn một cặp dHash gần giữa train/test. Bảng kết quả bên dưới có cả hai giao thức. [Danh sách cặp ảnh và nhóm](../../evaluation/reports/deeppcb_data_audit.json)

## Kết quả ở ngưỡng mặc định 0,25

```bash
.venv/bin/python -m evaluation.detection_eval \
  --data datasets/processed/deeppcb_yolo/official/data.yaml \
  --onnx models/deeppcb_yolo11n_official.onnx \
  --output evaluation/reports/detection_deeppcb_yolo11n_official.json
```

ONNX dùng `DetectorInspector.inspect()` và CPUExecutionProvider. Điểm vận hành dùng confidence ≥ 0,25, ghép một-một đúng lớp với IoU ≥ 0,50. AP dùng dự đoán từ confidence 0,001 và nội suy 101 điểm. Ảnh mẫu tốt (template DeepPCB, không lỗi) bị tính là **loại oan** khi detector trả ít nhất một dự đoán trên ngưỡng. Trên Kaggle, checkpoint PyTorch CUDA chấm cùng quy tắc và lệch ONNX tối đa 4,3e-07 mAP@50. [JSON YOLO11n](../../evaluation/reports/detection_deeppcb_yolo11n_official.json) · [YOLOv8n](../../evaluation/reports/detection_deeppcb_yolov8n_official.json) · [YOLO11s](../../evaluation/reports/detection_deeppcb_yolo11s_official.json) · [YOLO11n holdout](../../evaluation/reports/detection_deeppcb_yolo11n_group_holdout.json) · [YOLOv8n holdout](../../evaluation/reports/detection_deeppcb_yolov8n_group_holdout.json)

| Model | Giao thức | Ảnh test | mAP@50 | mAP@50:95 | Precision | Recall | F1 | Mẫu tốt bị loại oan |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | `official` | 500 | 0,9674 | 0,7634 | 0,9004 | 0,9618 | 0,9301 | 150 / 500 (30,0%) |
| YOLOv8n | `official` | 500 | 0,9607 | 0,7502 | 0,8753 | 0,9631 | 0,9171 | 177 / 500 (35,4%) |
| YOLO11s | `official` | 500 | 0,9638 | 0,7848 | 0,8870 | 0,9777 | 0,9302 | 179 / 500 (35,8%) |
| YOLO11n | `group_holdout` | 300 | 0,9749 | 0,7574 | 0,8150 | 0,9875 | 0,8930 | 196 / 300 (65,3%) |
| YOLOv8n | `group_holdout` | 300 | 0,9706 | 0,7260 | 0,8644 | 0,9865 | 0,9214 | 131 / 300 (43,7%) |

So với bản chạy thử 4 epoch (mAP@50 0,8868, loại oan 52,40% — [JSON](../../evaluation/reports/detection_deeppcb_smoke.json)), huấn luyện đầy đủ nâng mAP@50 lên 0,96–0,97 và giảm loại oan, nhưng **ở ngưỡng 0,25 vẫn loại oan 30–65% bo tốt**. Ngưỡng này không dùng được cho trạm thật. Hai giao thức có tập test khác nhau (500 và 300 ảnh), nên không so trực tiếp số tuyệt đối giữa hai nhóm dòng.

## Chọn ngưỡng vận hành trên tập validation

```bash
.venv/bin/python -m evaluation.detection_threshold_sweep \
  --data datasets/processed/deeppcb_yolo/official/data.yaml \
  --onnx models/deeppcb_yolo11n_official.onnx \
  --output evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json
```

Trạm ra quyết định theo **ảnh**: chỉ cần một dự đoán qua ngưỡng là bo bị loại. Script quét ngưỡng 0,25–0,95 trên tập **validation** (ảnh lỗi + mẫu tốt của val), chọn ngưỡng có tỷ lệ loại oan thấp nhất mà tỷ lệ **ảnh lỗi bị lọt** (không có dự đoán nào) ≤ 1%. Tập test chỉ được chấm tại ngưỡng đã chọn, nên không ảnh hưởng đến lựa chọn. [JSON quét ngưỡng YOLO11n](../../evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json)

| Model | Giao thức | Ngưỡng chọn trên val | Val: ảnh lỗi bị lọt | Val: mẫu tốt bị loại oan | Test: ảnh lỗi bị lọt | Test: mẫu tốt bị loại oan | Test: recall hộp | Test: precision hộp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | `official` | 0,80 | 0 / 100 (0,0%) | 8 / 100 (8,0%) | 2 / 500 (0,4%) | 20 / 500 (4,0%) | 0,7666 | 0,9865 |
| YOLOv8n | `official` | 0,80 | 1 / 100 (1,0%) | 4 / 100 (4,0%) | 2 / 500 (0,4%) | 45 / 500 (9,0%) | 0,8220 | 0,9692 |
| YOLO11s | `official` | 0,85 | 1 / 100 (1,0%) | 4 / 100 (4,0%) | 4 / 500 (0,8%) | 21 / 500 (4,2%) | 0,5315 | 0,9586 |
| YOLO11n | `group_holdout` | 0,80 | 0 / 120 (0,0%) | 24 / 120 (20,0%) | 0 / 300 (0,0%) | 24 / 300 (8,0%) | 0,8669 | 0,9841 |
| YOLOv8n | `group_holdout` | 0,85 | 0 / 120 (0,0%) | 11 / 120 (9,2%) | 1 / 300 (0,3%) | 32 / 300 (10,7%) | 0,7266 | 0,9760 |

Đường quét trên validation của YOLO11n `official`:

| Ngưỡng | 0,25 | 0,30 | 0,35 | 0,40 | 0,45 | 0,50 | 0,55 | 0,60 | 0,65 | 0,70 | 0,75 | 0,80 | 0,85 | 0,90 | 0,95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ảnh lỗi bị lọt (/100) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 69 | 100 |
| Mẫu tốt bị loại oan (/100) | 32 | 29 | 27 | 27 | 22 | 19 | 18 | 17 | 14 | 11 | 10 | 8 | 7 | 3 | 0 |

Đọc kết quả cho đúng:
- Với YOLO11n `official` ở ngưỡng 0,80, loại oan trên test giảm từ 30,0% xuống **4,0%**, ảnh lỗi bị lọt 2/500 (0,4%).
- Cái giá là **recall theo hộp giảm từ 0,9618 xuống 0,7666**: khoảng 23% hộp lỗi không được báo. Ảnh vẫn bị loại vì mỗi ảnh DeepPCB có trung bình khoảng 6 lỗi, chỉ cần bắt được một. Trên bo thật thường chỉ có 1 lỗi, nên tỷ lệ lọt theo hộp mới là con số an toàn hơn để ước lượng.
- Tập validation nhỏ (100–120 ảnh lỗi, 100–120 mẫu tốt), nên ngưỡng chọn có độ bất định lớn. Ví dụ YOLO11n `group_holdout` loại oan 20,0% trên val nhưng 8,0% trên test.
- Kết luận: detector **không đủ để tự cho PASS**. Trong SmartAOI, detector nên đi kèm golden sample và quy tắc REVIEW của Decision Engine.

## Theo lớp (YOLO11n `official`, ngưỡng 0,25)

| Lớp | Số hộp | AP@50 | AP@50:95 | Precision | Recall | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| open | 659 | 0,9737 | 0,6752 | 0,9411 | 0,9697 | 40 | 20 |
| short | 478 | 0,9172 | 0,6375 | 0,8251 | 0,9079 | 92 | 44 |
| mousebite | 586 | 0,9775 | 0,7546 | 0,9660 | 0,9710 | 20 | 17 |
| spur | 483 | 0,9728 | 0,7397 | 0,9662 | 0,9462 | 16 | 26 |
| spurious_copper | 464 | 0,9804 | 0,8928 | 0,8803 | 0,9828 | 62 | 8 |
| pin_hole | 470 | 0,9830 | 0,8804 | 0,8172 | 0,9894 | 104 | 5 |

`short` vẫn là lớp khó nhất (AP@50 thấp nhất, nhiều FP). `pin_hole` và `spurious_copper` có recall cao nhưng nhiều FP, là nguồn chính của loại oan trên mẫu tốt. [Ví dụ lỗi trong JSON](../../evaluation/reports/detection_deeppcb_yolo11n_official.json)

## Độ trễ trên máy phát triển (YOLO11n `official`)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m benchmarks.bench_detector \
  --data datasets/processed/deeppcb_yolo/official/data.yaml \
  --pt models/deeppcb_yolo11n_official.pt --onnx models/deeppcb_yolo11n_official.onnx \
  --output benchmarks/reports/detector_benchmark_yolo11n_official.json
```

Đo trên 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz và RTX 3050 Laptop 4 GB, 2 luồng CPU, 200 lượt sau 20 lượt khởi động, tổng thời gian gồm tiền xử lý, suy luận và hậu xử lý. Model ONNX nặng 10,67 MB, checkpoint PyTorch 5,52 MB. [JSON độ trễ](../../benchmarks/reports/detector_benchmark_yolo11n_official.json)

| Backend | Ảnh | P50 (ms) | P95 (ms) | Ảnh/giây |
|---|---:|---:|---:|---:|
| PyTorch CPU FP32 | 640 | 123,0 | 151,1 | 7,8 |
| ONNX Runtime CPU FP32 | 640 | 70,0 | 74,3 | 14,2 |
| PyTorch CUDA FP32 | 640 | 12,2 | 13,9 | 81,3 |
| PyTorch CUDA FP16 | 640 | 12,7 | 15,4 | 77,4 |
| PyTorch CPU FP32 | 512 | 80,1 | 92,7 | 12,2 |
| ONNX Runtime CPU FP32 | 512 | 43,9 | 52,0 | 22,4 |
| PyTorch CUDA FP32 | 512 | 11,0 | 12,2 | 91,5 |
| PyTorch CUDA FP16 | 512 | 11,1 | 13,1 | 89,1 |
| PyTorch CPU FP32 | 416 | 56,5 | 69,9 | 17,2 |
| ONNX Runtime CPU FP32 | 416 | 27,9 | 31,1 | 35,6 |
| PyTorch CUDA FP32 | 416 | 10,2 | 12,4 | 96,9 |
| PyTorch CUDA FP16 | 416 | 10,6 | 12,5 | 93,3 |

Inspector ONNX hiện dùng CPU: ở ảnh 640, P50 khoảng 70 ms. PyTorch CUDA nhanh hơn khoảng 5,7 lần (12,2 ms), nhưng đường GPU chưa được tích hợp vào inspector của pipeline. Số đo benchmark trên Kaggle (CPU Xeon 4 nhân ảo) nằm ở `benchmarks/reports/kaggle/`. Các số đó không đại diện cho máy trạm.

## Đối chiếu với Golden Sample

```bash
.venv/bin/python -m evaluation.golden_eval_deeppcb
```

Cùng tập test `official`, bỏ lớp khi ghép hộp một-một theo IoU giảm dần và yêu cầu IoU > 0,33. YOLO dùng hộp trực tiếp ở confidence 0,25. [JSON YOLO](../../evaluation/reports/detection_deeppcb_yolo11n_official.json) · [JSON Golden Sample](../../evaluation/reports/golden_deeppcb.json) · [Phương pháp Golden Sample](GOLDEN_EVAL.md)

| Phương pháp | Precision | Recall | F1 | Ảnh có ≥ 1 hộp ghép |
|---|---:|---:|---:|---:|
| YOLO11n ONNX (120 epoch), hộp trực tiếp | 0,9076 | 0,9694 | 0,9375 | 500 / 500 |
| Golden `none`, hộp sát | 0,0346 | 0,0411 | 0,0376 | 101 / 500 |
| Golden `orb`, hộp sát | 0,0617 | 0,0624 | 0,0621 | 152 / 500 |
| Golden `none`, hộp theo nhãn | 0,7893 | 0,9363 | 0,8565 | 500 / 500 |
| Golden `orb`, hộp theo nhãn | 0,9226 | 0,9334 | 0,9280 | 494 / 500 |

YOLO11n và Golden `orb` (hộp theo nhãn) có F1 gần nhau. Golden không cần dữ liệu lỗi có nhãn nhưng cần ảnh mẫu và căn chỉnh. YOLO cần nhãn nhưng cho tên lớp lỗi. Tỷ lệ loại oan chưa so trực tiếp được: Golden dùng mẫu tốt **mô phỏng** bằng nhiễu tổng hợp, YOLO dùng template DeepPCB. Kết quả chỉ bao phủ PCB trần (DeepPCB).

<!-- SOLDEF -->
