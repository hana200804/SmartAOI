# Đánh giá detector YOLO trên DeepPCB

**Kết quả sơ bộ từ lần huấn luyện cục bộ ngắn, 4 epoch.** Checkpoint YOLO11n dùng đầu vào `test`, kích thước 640 và split `official`. Báo cáo đo trên tập test chính thức cùng ảnh mẫu tốt tương ứng. [JSON đánh giá](../../evaluation/reports/detection_deeppcb_smoke.json) · [Cách huấn luyện](../TRAINING.md)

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

Script tính dHash 64 bit cho tất cả ảnh kiểm tra và đếm các cặp khác tập có khoảng cách Hamming ≤ 4. Kết quả đánh dấu ảnh cần xem lại. Các crop chồng nhau hoặc đường mạch lặp lại có thể cho detector thấy bố cục tương tự trong lúc học và lúc test. `group_holdout` giữ riêng nguyên nhóm và vẫn còn một cặp dHash gần giữa train/test. Chưa có chỉ số của mô hình được huấn luyện lại theo giao thức này. [Danh sách cặp ảnh và nhóm](../../evaluation/reports/deeppcb_data_audit.json)

## Đánh giá checkpoint

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m evaluation.detection_eval \
  --data datasets/processed/deeppcb_yolo/official/data.yaml \
  --onnx models/deeppcb_yolo11n_smoke.onnx \
  --pt models/deeppcb_yolo11n_smoke.pt --pt-device 0 \
  --output evaluation/reports/detection_deeppcb_smoke.json
```

ONNX dùng `DetectorInspector.inspect()` và CPUExecutionProvider. PyTorch CUDA chạy cùng letterbox, hậu xử lý và quy tắc chấm. Điểm vận hành dùng confidence ≥ 0,25, ghép một-một đúng lớp với IoU ≥ 0,50. AP dùng dự đoán từ confidence 0,001 và nội suy 101 điểm trên đường precision–recall. Cả hai phép chấm dùng NMS theo lớp, IoU 0,50 và tắt tiling. [JSON và tham số đo](../../evaluation/reports/detection_deeppcb_smoke.json)

| Backend | mAP@50 | mAP@50:95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| ONNX CPU | 0,8868 | 0,6356 | 0,7558 | 0,8783 | 0,8125 |
| PyTorch CUDA | 0,8867 | 0,6355 | 0,7552 | 0,8783 | 0,8121 |

| Backend | Ảnh lỗi có ≥ 1 phát hiện đúng | Ảnh lỗi bị bỏ sót | Hộp lỗi bị bỏ sót | Mẫu tốt bị loại oan |
|---|---:|---:|---:|---:|
| ONNX CPU | 500 / 500 (100%) | 0 / 500 (0%) | 382 / 3140 (12,17%) | 262 / 500 (52,40%) |
| PyTorch CUDA | 500 / 500 (100%) | 0 / 500 (0%) | 382 / 3140 (12,17%) | 262 / 500 (52,40%) |

Ảnh mẫu được tính là loại oan khi detector trả ít nhất một dự đoán trên ngưỡng. Mức 52,40% trên ảnh mẫu DeepPCB cho thấy ngưỡng 0,25 chưa phù hợp để tự động loại bo với checkpoint này. Mỗi ảnh test là một crop, nên tỷ lệ ở mức ảnh mô tả độ phủ trên crop DeepPCB. [Số đếm và ví dụ mẫu tốt](../../evaluation/reports/detection_deeppcb_smoke.json)

| Lớp | AP@50 ONNX | AP@50:95 ONNX | AP@50 PyTorch | AP@50:95 PyTorch | FP ONNX | FN ONNX |
|---|---:|---:|---:|---:|---:|---:|
| open | 0,8988 | 0,5606 | 0,8987 | 0,5602 | 102 | 84 |
| short | 0,6805 | 0,4237 | 0,6804 | 0,4237 | 324 | 130 |
| mousebite | 0,9112 | 0,6179 | 0,9111 | 0,6178 | 186 | 59 |
| spur | 0,9082 | 0,6156 | 0,9083 | 0,6162 | 64 | 71 |
| spurious_copper | 0,9651 | 0,8170 | 0,9650 | 0,8165 | 52 | 22 |
| pin_hole | 0,9568 | 0,7786 | 0,9568 | 0,7788 | 163 | 16 |

Ma trận nhầm lẫn ONNX ở ngưỡng vận hành. Hàng là nhãn thật, cột là dự đoán. Ma trận ghép một-một theo IoU giảm dần qua các lớp, để hộp đúng vị trí nhưng sai lớp hiện ở ngoài đường chéo. Hàng và cột nền đếm hộp không ghép được. [Hai ma trận trong JSON](../../evaluation/reports/detection_deeppcb_smoke.json)

| Nhãn thật \ Dự đoán | open | short | mousebite | spur | spurious_copper | pin_hole | Nền |
|---|---:|---:|---:|---:|---:|---:|---:|
| open | 552 | 2 | 46 | 2 | 8 | 0 | 49 |
| short | 7 | 342 | 4 | 11 | 1 | 4 | 109 |
| mousebite | 6 | 0 | 512 | 7 | 1 | 16 | 44 |
| spur | 2 | 5 | 25 | 399 | 6 | 0 | 46 |
| spurious_copper | 2 | 1 | 3 | 0 | 442 | 1 | 15 |
| pin_hole | 0 | 1 | 3 | 0 | 0 | 452 | 14 |
| Nền | 108 | 321 | 120 | 57 | 36 | 144 | 0 |

- `short` có AP@50 thấp nhất. Trong `group12000_12000052`, detector định vị gần hộp `short` với IoU 0,877 nhưng dự đoán `mousebite` với confidence 0,271. [Ví dụ lỗi trong JSON](../../evaluation/reports/detection_deeppcb_smoke.json)
- `group12000_12000017` có một hộp `spur` bị đổi thành `spurious_copper` dù IoU đạt 0,903 và confidence là 0,713. Đây là lỗi phân lớp trên một hộp định vị tốt. [Ví dụ lỗi trong JSON](../../evaluation/reports/detection_deeppcb_smoke.json)
- Trên ảnh mẫu tốt `group12000_12000001`, dự đoán `pin_hole` đạt confidence 0,523. Ca này vẫn bị loại nếu tăng ngưỡng từ 0,25 lên 0,50. [Ví dụ lỗi trong JSON](../../evaluation/reports/detection_deeppcb_smoke.json)

## Đối chiếu với Golden Sample

```bash
.venv/bin/python -m evaluation.golden_eval_deeppcb
```

Dùng cùng tập test chính thức, bỏ lớp khi ghép hộp một-một theo IoU giảm dần và yêu cầu IoU > 0,33. Golden Sample nhận cả ảnh kiểm tra và ảnh mẫu. Bảng giữ cả kết quả hộp sát và kết quả giãn hộp theo quy ước nhãn đã khóa trên trainval. ONNX dùng hộp trực tiếp từ detector ở confidence 0,25. [JSON YOLO](../../evaluation/reports/detection_deeppcb_smoke.json) · [JSON Golden Sample](../../evaluation/reports/golden_deeppcb.json) · [Phương pháp Golden Sample](GOLDEN_EVAL.md)

| Phương pháp | Precision | Recall | F1 | Ảnh có ≥ 1 hộp ghép |
|---|---:|---:|---:|---:|
| YOLO ONNX, hộp trực tiếp | 0,7895 | 0,9175 | 0,8487 | 500 / 500 |
| Golden `none`, hộp sát | 0,0346 | 0,0411 | 0,0376 | 101 / 500 |
| Golden `orb`, hộp sát | 0,0617 | 0,0624 | 0,0621 | 152 / 500 |
| Golden `none`, hộp theo nhãn | 0,7893 | 0,9363 | 0,8565 | 500 / 500 |
| Golden `orb`, hộp theo nhãn | 0,9226 | 0,9334 | 0,9280 | 494 / 500 |

Golden Sample dùng ảnh mẫu tốt **mô phỏng** bằng nhiễu tổng hợp để thử loại oan, và tính cả lỗi hệ thống. YOLO dùng các ảnh mẫu DeepPCB chưa thay đổi và đếm dự đoán qua ngưỡng. Cần cùng ảnh tốt và cùng quy tắc quyết định để so trực tiếp tỷ lệ loại oan. Kết quả hiện tại chỉ bao phủ PCB trần trong DeepPCB. Huấn luyện đầy đủ, phép thử theo nhóm giữ riêng, đầu vào composite và dữ liệu mối hàn SMT vẫn chưa có kết quả đo. [Báo cáo Golden Sample](GOLDEN_EVAL.md) · [Kế hoạch huấn luyện](../TRAINING.md)
