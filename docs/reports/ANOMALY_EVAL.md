# Phát hiện bất thường trên PCB lắp ráp bằng VisA

## Phương pháp

PatchCore và PaDiM tận dụng đặc trưng ImageNet từ `layer2` và `layer3` của torchvision. Cả hai chỉ cần ảnh bo chuẩn để fit. PatchCore xây ngân hàng đặc trưng và tìm láng giềng gần nhất bằng khoảng cách Euclid. Cài đặt này chiếu ngẫu nhiên các đặc trưng và chọn coreset tham lam từ một mẫu đều có giới hạn. Tỷ lệ `coreset_ratio` áp dụng trên mẫu ứng viên. PaDiM lấy một tập kênh ngẫu nhiên cố định và ước lượng Gaussian theo từng vị trí bằng thống kê gộp theo batch. Điểm Mahalanobis nhạy với thay đổi vị trí giữa các ảnh. [PatchCore](https://arxiv.org/abs/2106.08265) · [PaDiM](https://arxiv.org/abs/2011.08785)

Hai mô hình cho phép thử nghiệm nguyên mẫu trên máy có ít VRAM mà chỉ cần fit bộ nhớ hoặc thống kê. EfficientAD huấn luyện mạng student và autoencoder. FastFlow huấn luyện mô hình normalizing flow trên đặc trưng. Phạm vi so sánh ở đây gồm PatchCore và PaDiM. [EfficientAD](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html) · [FastFlow](https://arxiv.org/abs/2111.07677)

## Quy trình tái lập

```bash
.venv/bin/python scripts/download_visa.py
.venv/bin/python -m evaluation.anomaly_eval_visa
.venv/bin/python -m evaluation.anomaly_eval_visa --classes pcb1 --limit 12
.venv/bin/python -m pytest -q tests/test_anomaly.py
.venv/bin/ruff check vision/anomaly scripts/download_visa.py evaluation/anomaly_eval_visa.py tests/test_anomaly.py
.venv/bin/ruff format --check vision/anomaly scripts/download_visa.py evaluation/anomaly_eval_visa.py tests/test_anomaly.py
```

Script dùng split `1cls.csv` chính thức. Mỗi lớp giữ lại 10% ảnh chuẩn của tập train theo seed để hiệu chuẩn bằng phân vị, phần còn lại dùng để fit. Tập test có ảnh chuẩn và ảnh lỗi. AUROC pixel lấy mẫu đều có seed trong từng ảnh ở kích thước gốc. F1 tối đa và điểm vận hành `recall ≥ 95%` chọn ngưỡng trên tập test nên mang tính lạc quan. Việc chọn artifact theo AUROC ảnh trên tập test cũng cần được xác nhận lại trên dữ liệu độc lập.

Lượt đo đầy đủ dùng ảnh đầu vào 256 × 256, seed 42, phân vị chuẩn 95 và tối đa 8.192 pixel lấy mẫu mỗi ảnh. PatchCore dùng tối đa 8.192 ứng viên mỗi lần fit và chọn coreset với tỷ lệ 0,1. PaDiM dùng 100 kênh. Điểm cấp ảnh là cực đại trên lưới đặc trưng. Bản đồ được nội suy tới kích thước xử lý, làm mượt Gaussian với `σ=4` ở kích thước này rồi nội suy về kích thước ảnh gốc. Độ trễ batch 1 đo sau warmup, gồm tiền xử lý, suy luận và trả bản đồ gốc. Thời gian đọc JPEG nằm ngoài phép đo độ trễ và nằm trong thời gian fit. [Tệp kết quả và cấu hình](../../evaluation/reports/anomaly_visa.json)

## Kết quả theo lớp và phương pháp

R18 là ResNet-18, WRN là Wide ResNet-50-2. Mỗi lớp có 100 ảnh lỗi. PCB1 và PCB2 có 100 ảnh chuẩn test mỗi lớp, PCB3 và PCB4 có 101 ảnh chuẩn test mỗi lớp. Tại ngưỡng hiệu chuẩn, FRR là tỷ lệ bo chuẩn bị báo lỗi và thứ tự ma trận là TN/FP/FN/TP. F1-max và FRR tại recall ≥ 95% dùng ngưỡng tối ưu chọn trên tập test. Các giá trị trong bảng được làm tròn từ JSON.

| Lớp | Phương pháp | AUROC ảnh | AUROC pixel | F1-max (ngưỡng) | Ngưỡng hiệu chuẩn | Recall / bỏ sót | FRR | TN/FP/FN/TP | FRR ở recall ≥ 95% (ngưỡng test) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PCB1 | PatchCore R18 | 0.8766 | 0.9911 | 0.8368 (2.1238) | 2.4070 | 54% / 46% | 12.00% | 88/12/46/54 | 34.00% (2.1978) |
| PCB1 | PaDiM R18 | 0.8651 | 0.9882 | 0.8255 (11.0757) | 14.3995 | 63% / 37% | 11.00% | 89/11/37/63 | 38.00% (11.2180) |
| PCB1 | PatchCore WRN | 0.9082 | 0.9928 | 0.8482 (16.4868) | 18.3130 | 51% / 49% | 4.00% | 96/4/49/51 | 29.00% (16.4868) |
| PCB2 | PatchCore R18 | 0.8377 | 0.9789 | 0.7897 (1.8667) | 1.9299 | 60% / 40% | 5.00% | 95/5/40/60 | 72.00% (1.7481) |
| PCB2 | PaDiM R18 | 0.7817 | 0.9769 | 0.7658 (11.0157) | 15.3723 | 34% / 66% | 10.00% | 90/10/66/34 | 76.00% (9.4096) |
| PCB2 | PatchCore WRN | 0.8253 | 0.9757 | 0.7830 (15.0935) | 16.3847 | 63% / 37% | 17.00% | 83/17/37/63 | 67.00% (14.4404) |
| PCB3 | PatchCore R18 | 0.8286 | 0.9816 | 0.7658 (1.8889) | 2.0727 | 48% / 52% | 9.90% | 91/10/52/48 | 54.46% (1.8325) |
| PCB3 | PaDiM R18 | 0.7071 | 0.9795 | 0.7019 (10.2742) | 18.1051 | 31% / 69% | 11.88% | 89/12/69/31 | 77.23% (10.0746) |
| PCB3 | PatchCore WRN | 0.8714 | 0.9784 | 0.7897 (16.0847) | 17.0548 | 53% / 47% | 5.94% | 95/6/47/53 | 52.48% (15.2260) |
| PCB4 | PatchCore R18 | 0.9743 | 0.9805 | 0.9254 (1.9679) | 1.9940 | 89% / 11% | 5.94% | 95/6/11/89 | 12.87% (1.9322) |
| PCB4 | PaDiM R18 | 0.9464 | 0.9687 | 0.9082 (12.1645) | 12.7063 | 91% / 9% | 10.89% | 90/11/9/91 | 17.82% (11.6203) |
| PCB4 | PatchCore WRN | 0.9806 | 0.9780 | 0.9360 (15.9829) | 16.0808 | 92% / 8% | 7.92% | 93/8/8/92 | 7.92% (15.9829) |

PatchCore có AUROC ảnh cao nhất ở cả bốn lớp. PCB4 cho khả năng phân biệt tốt nhất. Với artifact PCB2 được chọn theo AUROC ảnh, đạt recall 95% trên test vẫn khiến 72,00% bo chuẩn bị báo lỗi. Ở PCB3, PatchCore R18 có AUROC pixel cao hơn PatchCore WRN, còn WRN có AUROC ảnh cao hơn và được lưu làm artifact. [Kết quả đầy đủ](../../evaluation/reports/anomaly_visa.json)

## Tài nguyên và độ trễ

Lượt đánh giá đầy đủ kéo dài 309.23 giây trên NVIDIA GeForce RTX 3050 Laptop GPU, với PyTorch `2.15.0+cu132` và torchvision `0.29.2+cu132`. Mỗi ô độ trễ ghi trung bình / P50 / P95 / P99, tính bằng ms trên 32 ảnh mỗi thiết bị sau 3 lượt warmup. VRAM đỉnh lấy từ `torch.cuda.max_memory_allocated` của lượt đo. RSS là mức cao nhất của cả tiến trình tích lũy đến thời điểm đo.

| Lớp | Phương pháp | GPU (ms) | CPU (ms) | Fit (s) | VRAM đỉnh (MiB) | RSS đỉnh (MiB) | Artifact (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| PCB1 | PatchCore R18 | 12.16 / 11.66 / 16.31 / 17.55 | 48.69 / 48.37 / 70.06 / 72.10 | 13.89 | 75.99 | 1590.84 | 11.86 |
| PCB1 | PaDiM R18 | 9.26 / 9.11 / 10.49 / 10.62 | 30.50 / 28.50 / 39.60 / 42.12 | 12.89 | 260.74 | 1590.84 | 50.11 |
| PCB1 | PatchCore WRN | 20.67 / 20.36 / 24.92 / 27.08 | 210.50 / 224.02 / 286.71 / 302.47 | 18.32 | 278.49 | 1695.56 | 99.87 |
| PCB2 | PatchCore R18 | 11.26 / 10.68 / 15.61 / 18.11 | 36.41 / 36.45 / 41.15 / 42.08 | 12.39 | 75.99 | 1695.56 | 11.86 |
| PCB2 | PaDiM R18 | 10.82 / 10.64 / 12.48 / 13.12 | 43.24 / 38.53 / 61.24 / 71.16 | 11.80 | 261.52 | 1695.56 | 50.11 |
| PCB2 | PatchCore WRN | 18.26 / 17.88 / 20.77 / 20.83 | 185.36 / 174.04 / 225.56 / 261.63 | 16.20 | 278.49 | 1695.56 | 99.87 |
| PCB3 | PatchCore R18 | 14.64 / 12.95 / 22.75 / 31.83 | 55.10 / 50.02 / 79.31 / 96.73 | 12.11 | 75.99 | 1695.56 | 11.86 |
| PCB3 | PaDiM R18 | 11.37 / 10.59 / 17.18 / 19.49 | 42.07 / 39.80 / 65.56 / 70.45 | 12.02 | 261.52 | 1695.56 | 50.11 |
| PCB3 | PatchCore WRN | 18.86 / 17.96 / 23.17 / 23.96 | 199.81 / 193.58 / 268.78 / 278.06 | 16.94 | 278.49 | 1695.56 | 99.87 |
| PCB4 | PatchCore R18 | 11.68 / 11.54 / 12.88 / 13.70 | 38.04 / 37.98 / 46.32 / 49.71 | 14.20 | 75.99 | 1695.56 | 11.86 |
| PCB4 | PaDiM R18 | 12.38 / 11.83 / 16.37 / 17.95 | 50.36 / 48.32 / 68.11 / 78.27 | 10.86 | 260.74 | 1695.56 | 50.11 |
| PCB4 | PatchCore WRN | 18.30 / 18.09 / 19.65 / 21.19 | 163.33 / 157.13 / 208.68 / 234.60 | 16.32 | 278.49 | 1695.56 | 99.87 |

Bộ artifact được giữ trong `models/` gồm PatchCore WRN cho PCB1, PCB3 và PCB4, cùng PatchCore R18 cho PCB2. Tổng dung lượng là 326,608,509 byte. Từng artifact chứa backbone đóng băng và trạng thái đã fit.

## API tích hợp

- `scripts/download_visa.py` tải và kiểm tra tập PCB. `vision/anomaly/` cài đặt mô hình, hiệu chuẩn, lưu/nạp và adapter. `evaluation/anomaly_eval_visa.py` ghi số liệu vào `evaluation/reports/anomaly_visa.json`, các ảnh phủ vào `docs/reports/assets/` và artifact vào `models/`. `tests/test_anomaly.py` kiểm tra các trường hợp tổng hợp và hai ảnh VisA. [Giấy phép dữ liệu và trọng số](../DATASETS_AND_LICENSES.md)
- `FeatureBackbone(name="resnet18", *, weights="DEFAULT", device="auto", amp=False)` tạo bộ trích đặc trưng. Dùng `weights=None` để kiểm thử ngoại tuyến.
- `PatchCore(backbone, image_size=256, coreset_ratio=0.1, k=1)` và `PaDiM(backbone, d=100, image_size=256)` đều có `fit(images)`, `predict(image)` và `predict_batch(images)`. Ảnh vào là BGR `uint8` và kết quả suy luận gồm điểm thô cùng bản đồ `float32`.
- `normal_threshold(scores, percentile=95.0)` và `labeled_thresholds(scores, labels, min_recall=0.95)` phục vụ hiệu chuẩn. `save_artifact(path, model, *, threshold, normalization_stats, train_info)` lưu cả backbone và tham số đã fit. `load_artifact(path, device="auto")` trả về mô hình, ngưỡng và phiên bản có mã băm. Inspector nạp các tensor trong artifact để chạy độc lập với tập VisA và kho trọng số.
- `AnomalyInspector.from_artifact(path, device="auto", *, pixel_threshold=0.5, min_area=20)` nạp mô hình cho SmartAOI. Gọi `warmup()` trước khi dùng `inspect(image, context)`. Lỗi ảnh hoặc suy luận tạo `InspectorOutput(ok=False)` với mã lỗi phù hợp.

## Ngưỡng vận hành

Inspector chuẩn hóa điểm thô và bản đồ bằng `clip(0.5 * score / threshold, 0, 1)`. Ngưỡng hiệu chuẩn thô `T` tương ứng `0.50` trên thang chuẩn hóa. Theo riêng điểm ảnh, recipe mặc định dùng `PASS` dưới `0.40` (`0.8T`), `REVIEW` từ `0.40` đến dưới `0.60`, và `FAIL` từ `0.60` (`1.2T`). Các vùng liên thông và các inspector khác còn chịu quy tắc quyết định của recipe.

Bảng dưới dùng riêng điểm ảnh của các artifact được chọn để áp dụng hai ngưỡng mặc định trên tập test VisA.

| Lớp | Artifact | T | Recall / FRR ở REVIEW hoặc FAIL | Recall / FRR ở FAIL |
|---|---|---:|---:|---:|
| PCB1 | `patchcore_visa_pcb1.pt` | 18.3130 | 100% / 93.00% | 20% / 0.00% |
| PCB2 | `patchcore_visa_pcb2.pt` | 1.9299 | 100% / 100.00% | 30% / 2.00% |
| PCB3 | `patchcore_visa_pcb3.pt` | 17.0548 | 100% / 100.00% | 26% / 0.00% |
| PCB4 | `patchcore_visa_pcb4.pt` | 16.0808 | 100% / 100.00% | 35% / 0.00% |

Giữ cặp `0.40`/`0.60` cho demo có người kiểm tra. Trên bốn artifact VisA, ngưỡng REVIEW mặc định giữ lại 93–100% bo chuẩn, nên lưu lượng chuyển kiểm thủ công sẽ cao nếu phân bố điểm tương tự. Khi có dữ liệu trạm, đặt ngưỡng REVIEW theo mục tiêu recall trên tập xác nhận có nhãn và kiểm tra FRR tương ứng. Đặt ngưỡng FAIL cao hơn dựa trên tỷ lệ báo nhầm chấp nhận được, rồi xác nhận cả hai ngưỡng trên một tập độc lập. Chỉ cân nhắc PASS tự động sau khi xác nhận tỷ lệ bỏ sót ở ngưỡng REVIEW đạt yêu cầu theo từng mã bo. [Số liệu các ngưỡng](../../evaluation/reports/anomaly_visa.json)

## Phân tích lỗi

Với mỗi artifact được chọn, ảnh phủ gồm bo tốt được nhận đúng ở giữa phân bố điểm, ca phát hiện có điểm cao nhất, ca bỏ sót có điểm thấp nhất và ca báo nhầm có điểm cao nhất, tính tại `T`. Đường trắng đánh dấu biên mask gốc. Màu nóng biểu thị điểm pixel cao sau chuẩn hóa.

- PCB1 `060.JPG` có mask nhỏ giữa các đường mạch phía trên cụm chân cắm. Bản đồ ở vùng đó yếu. Ca báo nhầm `0730.JPG` nổi bật trên nền phía dưới bên phải ngoài bo. [Bỏ sót](assets/anomaly_pcb1_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb1_patchcore_wide_resnet50_2_fp.jpg)
- PCB2 `050.JPG` có mask dọc một chân cắm mảnh và bản đồ phản hồi yếu trên chân đó. Ca báo nhầm `0011.JPG` có điểm nóng trên nền bên phải bo. [Bỏ sót](assets/anomaly_pcb2_patchcore_resnet18_fn.jpg) · [Báo nhầm](assets/anomaly_pcb2_patchcore_resnet18_fp.jpg)
- PCB3 `068.JPG` có mask hẹp ở mép trên của đầu nối, trên một vùng điểm thấp. Ở ca báo nhầm `0958.JPG`, bản đồ tăng điểm quanh các vệt trên nền bên trái và bên dưới đầu nối. [Bỏ sót](assets/anomaly_pcb3_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb3_patchcore_wide_resnet50_2_fp.jpg)
- PCB4 `072.JPG` có mask nhỏ trên linh kiện ở nửa phải, tại vùng phản hồi yếu. Điểm nóng trong ảnh báo nhầm `0688.JPG` trùng với một vệt nhỏ trên nền bên trái cổng USB. [Bỏ sót](assets/anomaly_pcb4_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb4_patchcore_wide_resnet50_2_fp.jpg)

Xem thêm ảnh bo chuẩn được nhận đúng và ảnh lỗi được phát hiện. [PCB1 chuẩn](assets/anomaly_pcb1_patchcore_wide_resnet50_2_tn.jpg) · [PCB1 lỗi](assets/anomaly_pcb1_patchcore_wide_resnet50_2_tp.jpg) · [PCB2 chuẩn](assets/anomaly_pcb2_patchcore_resnet18_tn.jpg) · [PCB2 lỗi](assets/anomaly_pcb2_patchcore_resnet18_tp.jpg) · [PCB3 chuẩn](assets/anomaly_pcb3_patchcore_wide_resnet50_2_tn.jpg) · [PCB3 lỗi](assets/anomaly_pcb3_patchcore_wide_resnet50_2_tp.jpg) · [PCB4 chuẩn](assets/anomaly_pcb4_patchcore_wide_resnet50_2_tn.jpg) · [PCB4 lỗi](assets/anomaly_pcb4_patchcore_wide_resnet50_2_tp.jpg)

## Giới hạn

VisA là ảnh bo lắp ráp công khai. Ánh sáng, góc nhìn, độ phóng đại và gá giữ khác với mỗi trạm SMT. Thu ảnh golden theo từng mã sản phẩm, phiên bản bo và trường nhìn, rồi hiệu chuẩn lại trên ảnh chuẩn của trạm. Dùng một tập xác nhận có lỗi đã phân loại để kiểm tra tỷ lệ bỏ sót và tỷ lệ giữ bo chuẩn trước khi áp dụng ngưỡng tự động. Thu nhỏ toàn bộ ảnh làm mất chi tiết chân linh kiện, còn Gaussian có thể làm lan vùng nổi bật. [AWS Open Data](https://registry.opendata.aws/visa/)
