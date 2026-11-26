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

Lượt đo đầy đủ dùng ảnh đầu vào 256 × 256, seed 42, phân vị chuẩn 95 và tối đa 8.192 pixel lấy mẫu mỗi ảnh. PatchCore mặc định dùng tối đa 262.144 ứng viên mỗi lần fit và giữ tối đa 8.384 patch. Vị trí patch trong bộ nhớ được tái sử dụng giữa các batch. Phép chiếu giữ 64 chiều và khoảng cách khi chọn coreset được tính theo khối. PaDiM dùng 100 kênh. Điểm cấp ảnh là cực đại trên lưới đặc trưng. Bản đồ được nội suy tới kích thước xử lý, làm mượt Gaussian với `σ=4` ở kích thước này rồi nội suy về kích thước ảnh gốc. Độ trễ batch 1 đo sau warmup, gồm tiền xử lý, suy luận và trả bản đồ gốc. Thời gian đọc JPEG nằm ngoài phép đo độ trễ và nằm trong thời gian fit. [Tệp kết quả và cấu hình](../../evaluation/reports/anomaly_visa.json)

## Kết quả theo lớp và phương pháp

R18 là ResNet-18, WRN là Wide ResNet-50-2. Mỗi lớp có 100 ảnh lỗi. PCB1 và PCB2 có 100 ảnh chuẩn test mỗi lớp, PCB3 và PCB4 có 101 ảnh chuẩn test mỗi lớp. Tại ngưỡng hiệu chuẩn, FRR là tỷ lệ bo chuẩn bị báo lỗi và thứ tự ma trận là TN/FP/FN/TP. F1-max và FRR tại recall ≥ 95% dùng ngưỡng tối ưu chọn trên tập test. Các giá trị trong bảng được làm tròn từ JSON.

| Lớp | Phương pháp | AUROC ảnh | AUROC pixel | F1-max (ngưỡng) | Ngưỡng hiệu chuẩn | Recall / bỏ sót | FRR | TN/FP/FN/TP | FRR ở recall ≥ 95% (ngưỡng test) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PCB1 | PatchCore R18 | 0.9309 | 0.9958 | 0.8713 (1.6940) | 1.7223 | 82% / 18% | 11.00% | 89/11/18/82 | 28.00% (1.6580) |
| PCB1 | PaDiM R18 | 0.8651 | 0.9882 | 0.8255 (11.0757) | 14.3995 | 63% / 37% | 11.00% | 89/11/37/63 | 38.00% (11.2180) |
| PCB1 | PatchCore WRN | 0.9416 | 0.9961 | 0.8762 (13.4466) | 13.7674 | 87% / 13% | 15.00% | 85/15/13/87 | 24.00% (13.2214) |
| PCB2 | PatchCore R18 | 0.9193 | 0.9846 | 0.8602 (1.5986) | 1.6589 | 76% / 24% | 6.00% | 94/6/24/76 | 40.00% (1.4860) |
| PCB2 | PaDiM R18 | 0.7817 | 0.9769 | 0.7658 (11.0157) | 15.3723 | 34% / 66% | 10.00% | 90/10/66/34 | 76.00% (9.4096) |
| PCB2 | PatchCore WRN | 0.9016 | 0.9825 | 0.8098 (13.1098) | 14.1215 | 72% / 28% | 7.00% | 93/7/28/72 | 49.00% (12.5522) |
| PCB3 | PatchCore R18 | 0.9062 | 0.9866 | 0.8531 (1.6299) | 1.7600 | 60% / 40% | 5.94% | 95/6/40/60 | 43.56% (1.5721) |
| PCB3 | PaDiM R18 | 0.7071 | 0.9795 | 0.7019 (10.2742) | 18.1051 | 31% / 69% | 11.88% | 89/12/69/31 | 77.23% (10.0746) |
| PCB3 | PatchCore WRN | 0.9354 | 0.9840 | 0.8824 (14.0435) | 14.7356 | 72% / 28% | 2.97% | 98/3/28/72 | 35.64% (13.3914) |
| PCB4 | PatchCore R18 | 0.9899 | 0.9838 | 0.9604 (1.6877) | 1.6581 | 97% / 3% | 6.93% | 94/7/3/97 | 3.96% (1.7043) |
| PCB4 | PaDiM R18 | 0.9464 | 0.9687 | 0.9082 (12.1645) | 12.7063 | 91% / 9% | 10.89% | 90/11/9/91 | 17.82% (11.6203) |
| PCB4 | PatchCore WRN | 0.9914 | 0.9832 | 0.9552 (14.0412) | 13.3227 | 97% / 3% | 10.89% | 90/11/3/97 | 3.96% (14.3771) |

Mỗi artifact được chọn theo AUROC ảnh cao nhất của lớp. Các mũi tên đi từ artifact lượt gốc đến artifact chạy lại với mặc định mới. Cột FRR cuối chọn ngưỡng trên test.

| Lớp | Artifact mới | AUROC ảnh gốc → mới | Recall ở ngưỡng hiệu chuẩn gốc → mới | FRR ở recall ≥ 95% gốc → mới |
|---|---|---:|---:|---:|
| PCB1 | PatchCore WRN | 0.9082 → 0.9416 | 51% → 87% | 29.00% → 24.00% |
| PCB2 | PatchCore R18 | 0.8377 → 0.9193 | 60% → 76% | 72.00% → 40.00% |
| PCB3 | PatchCore WRN | 0.8714 → 0.9354 | 53% → 72% | 52.48% → 35.64% |
| PCB4 | PatchCore WRN | 0.9806 → 0.9914 | 92% → 97% | 7.92% → 3.96% |

[Lượt đánh giá ban đầu](../../evaluation/reports/anomaly_visa_baseline.json) · [Lượt đánh giá với mặc định mới](../../evaluation/reports/anomaly_visa.json)

## Tài nguyên và độ trễ

Lượt đánh giá đầy đủ kéo dài 267.49 giây trên NVIDIA GeForce RTX 3050 Laptop GPU, với PyTorch `2.15.0+cu132` và torchvision `0.29.2+cu132`. Mỗi ô độ trễ ghi trung bình / P50 / P95 / P99, tính bằng ms trên 32 ảnh mỗi thiết bị sau 3 lượt warmup. VRAM đỉnh lấy từ `torch.cuda.max_memory_allocated` của lượt đo. RSS là mức cao nhất của cả tiến trình tích lũy đến thời điểm đo.

| Lớp | Phương pháp | GPU (ms) | CPU (ms) | Fit (s) | VRAM đỉnh (MiB) | RSS đỉnh (MiB) | Artifact (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| PCB1 | PatchCore R18 | 11.54 / 11.35 / 12.10 / 14.34 | 49.76 / 49.95 / 51.88 / 52.64 | 12.68 | 601.33 | 1624.66 | 22.94 |
| PCB1 | PaDiM R18 | 8.47 / 8.26 / 9.63 / 11.37 | 22.38 / 22.28 / 23.66 / 25.12 | 8.20 | 260.74 | 1738.15 | 50.11 |
| PCB1 | PatchCore WRN | 24.71 / 24.67 / 25.49 / 25.86 | 206.37 / 206.35 / 212.42 / 212.68 | 16.78 | 1843.99 | 2109.33 | 144.19 |
| PCB2 | PatchCore R18 | 11.25 / 11.04 / 12.02 / 13.79 | 46.27 / 46.17 / 48.53 / 50.62 | 12.64 | 602.34 | 2109.33 | 22.94 |
| PCB2 | PaDiM R18 | 7.88 / 7.78 / 8.25 / 8.52 | 23.00 / 22.92 / 25.39 / 26.31 | 7.06 | 261.52 | 2109.33 | 50.11 |
| PCB2 | PatchCore WRN | 24.73 / 24.68 / 25.59 / 25.82 | 204.36 / 203.49 / 209.46 / 210.73 | 16.96 | 1850.01 | 2191.05 | 144.19 |
| PCB3 | PatchCore R18 | 11.15 / 10.96 / 11.78 / 13.57 | 46.29 / 45.95 / 48.72 / 49.90 | 11.19 | 602.34 | 2191.05 | 22.94 |
| PCB3 | PaDiM R18 | 8.33 / 8.33 / 8.77 / 8.97 | 23.92 / 23.45 / 26.26 / 27.39 | 6.70 | 261.52 | 2191.05 | 50.11 |
| PCB3 | PatchCore WRN | 24.55 / 24.56 / 25.40 / 25.44 | 210.91 / 204.37 / 249.06 / 258.04 | 16.03 | 1850.00 | 2191.05 | 144.19 |
| PCB4 | PatchCore R18 | 11.98 / 11.78 / 12.86 / 14.88 | 49.46 / 49.48 / 51.36 / 52.25 | 12.30 | 601.33 | 2191.05 | 22.94 |
| PCB4 | PaDiM R18 | 8.45 / 8.35 / 8.96 / 9.24 | 24.51 / 24.50 / 25.39 / 25.97 | 7.78 | 260.74 | 2191.05 | 50.11 |
| PCB4 | PatchCore WRN | 25.17 / 25.15 / 26.15 / 26.23 | 215.14 / 212.01 / 235.04 / 244.32 | 16.72 | 1843.99 | 2191.05 | 144.19 |

Bốn artifact trong `models/` chiếm tổng cộng 477,646,717 byte. Từng artifact chứa backbone đóng băng và trạng thái đã fit.

## Ablation PatchCore và nguyên nhân

```bash
.venv/bin/python -m evaluation.anomaly_eval_visa --patchcore-ablation --classes pcb1 pcb2 pcb3 --report evaluation/reports/anomaly_visa_ablation.json
```

Đối chứng giữ nguyên split, seed, ảnh đầu vào, backbone, phép chiếu, `k=1`, quy trình lấy mẫu pixel và ngưỡng hiệu chuẩn. Lượt gốc giữ 820 patch sau khi chọn từ tối đa 8.192 ứng viên. Với hai giới hạn lớn hơn, mỗi lượt được chạy ở cả hai kích thước bank. So sánh các dòng cùng 820 patch để đo tác động của số ứng viên, và so sánh 820 với 8.384 patch ở cùng một giới hạn để đo tác động của kích thước bank. Với PCB1–PCB3, bank mở rộng xấp xỉ 1% tổng patch dùng để fit. Giới hạn 8.192 không đủ để chứa 8.384 patch. [Kết quả và cấu hình ablation](../../evaluation/reports/anomaly_visa_ablation.json)

Các độ trễ là P95 của suy luận batch 1. JSON ghi thêm trung bình, P50, P99, ngưỡng và ma trận nhầm lẫn cho từng lượt. Cột VRAM là mức đỉnh cấp phát của PyTorch. Kích thước artifact được đo bằng tệp lưu tạm.

| Lớp | Backbone | Ứng viên tối đa | Bank | AUROC ảnh | AUROC pixel | F1-max | Fit (s) | VRAM (MiB) | Artifact (MiB) | P95 GPU (ms) | P95 CPU (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PCB1 | R18 | 8,192 | 820 | 0.8766 | 0.9911 | 0.8368 | 9.36 | 64.15 | 11.86 | 9.05 | 24.15 |
| PCB1 | R18 | 65,536 | 820 | 0.8707 | 0.9900 | 0.8113 | 9.59 | 159.38 | 11.86 | 9.57 | 26.42 |
| PCB1 | R18 | 65,536 | 8,384 | 0.9062 | 0.9948 | 0.8476 | 10.99 | 159.44 | 22.94 | 19.64 | 71.48 |
| PCB1 | R18 | 262,144 | 820 | 0.8698 | 0.9874 | 0.8122 | 9.82 | 601.27 | 11.86 | 11.53 | 23.49 |
| PCB1 | R18 | 262,144 | 8,384 | 0.9309 | 0.9958 | 0.8713 | 13.47 | 601.33 | 22.94 | 11.86 | 55.32 |
| PCB1 | WRN | 8,192 | 820 | 0.9082 | 0.9928 | 0.8482 | 13.39 | 230.65 | 99.87 | 17.80 | 178.48 |
| PCB1 | WRN | 65,536 | 820 | 0.8982 | 0.9928 | 0.8402 | 14.28 | 568.95 | 99.87 | 18.76 | 121.79 |
| PCB1 | WRN | 65,536 | 8,384 | 0.9193 | 0.9965 | 0.8473 | 15.14 | 568.95 | 144.19 | 26.47 | 258.71 |
| PCB1 | WRN | 262,144 | 820 | 0.9032 | 0.9939 | 0.8416 | 13.66 | 1843.93 | 99.87 | 17.09 | 114.29 |
| PCB1 | WRN | 262,144 | 8,384 | 0.9416 | 0.9961 | 0.8762 | 16.58 | 1843.99 | 144.19 | 25.87 | 220.88 |
| PCB2 | R18 | 8,192 | 820 | 0.8377 | 0.9789 | 0.7897 | 9.24 | 64.15 | 11.86 | 10.55 | 22.61 |
| PCB2 | R18 | 65,536 | 820 | 0.8629 | 0.9772 | 0.7935 | 8.89 | 160.89 | 11.86 | 10.53 | 21.86 |
| PCB2 | R18 | 65,536 | 8,384 | 0.9312 | 0.9842 | 0.8856 | 9.65 | 160.95 | 22.94 | 12.40 | 48.33 |
| PCB2 | R18 | 262,144 | 820 | 0.8652 | 0.9789 | 0.8235 | 9.13 | 602.28 | 11.86 | 10.72 | 21.13 |
| PCB2 | R18 | 262,144 | 8,384 | 0.9193 | 0.9846 | 0.8602 | 12.33 | 602.34 | 22.94 | 12.40 | 51.51 |
| PCB2 | WRN | 8,192 | 820 | 0.8253 | 0.9757 | 0.7830 | 13.00 | 230.65 | 99.87 | 16.99 | 121.06 |
| PCB2 | WRN | 65,536 | 820 | 0.8419 | 0.9747 | 0.8022 | 13.44 | 568.95 | 99.87 | 17.08 | 110.71 |
| PCB2 | WRN | 65,536 | 8,384 | 0.8936 | 0.9823 | 0.8216 | 13.73 | 568.95 | 144.19 | 26.03 | 206.74 |
| PCB2 | WRN | 262,144 | 820 | 0.8543 | 0.9705 | 0.7821 | 13.18 | 1849.96 | 99.87 | 16.88 | 113.08 |
| PCB2 | WRN | 262,144 | 8,384 | 0.9016 | 0.9825 | 0.8098 | 16.63 | 1850.01 | 144.19 | 25.81 | 228.03 |
| PCB3 | R18 | 8,192 | 820 | 0.8286 | 0.9816 | 0.7658 | 8.87 | 64.15 | 11.86 | 12.06 | 26.00 |
| PCB3 | R18 | 65,536 | 820 | 0.8508 | 0.9830 | 0.7962 | 7.68 | 160.89 | 11.86 | 10.41 | 22.84 |
| PCB3 | R18 | 65,536 | 8,384 | 0.8620 | 0.9856 | 0.7964 | 8.75 | 160.95 | 22.94 | 12.99 | 53.71 |
| PCB3 | R18 | 262,144 | 820 | 0.8535 | 0.9793 | 0.8142 | 7.73 | 602.28 | 11.86 | 9.98 | 22.92 |
| PCB3 | R18 | 262,144 | 8,384 | 0.9062 | 0.9866 | 0.8531 | 11.32 | 602.34 | 22.94 | 11.37 | 50.88 |
| PCB3 | WRN | 8,192 | 820 | 0.8714 | 0.9784 | 0.7897 | 11.78 | 230.65 | 99.87 | 16.49 | 119.63 |
| PCB3 | WRN | 65,536 | 820 | 0.9052 | 0.9792 | 0.8224 | 12.38 | 568.95 | 99.87 | 16.89 | 119.16 |
| PCB3 | WRN | 65,536 | 8,384 | 0.9154 | 0.9847 | 0.8318 | 13.42 | 568.95 | 144.19 | 26.23 | 226.13 |
| PCB3 | WRN | 262,144 | 820 | 0.8955 | 0.9703 | 0.8148 | 12.69 | 1849.94 | 99.87 | 16.75 | 114.67 |
| PCB3 | WRN | 262,144 | 8,384 | 0.9354 | 0.9840 | 0.8824 | 16.20 | 1850.00 | 144.19 | 25.89 | 218.73 |

Mở rộng tập ứng viên từ 8.192 lên 262.144, giữ bank ở 820 patch, tăng AUROC ảnh trung bình từ 0,8580 lên 0,8736. Bốn trong sáu cặp lớp/backbone cải thiện, còn cả hai backbone trên PCB1 giảm. Tăng kích thước bank từ 820 lên 8.384 tại giới hạn 262.144 giúp cả sáu cặp và đưa trung bình lên 0,9225. So với lượt gốc, AUROC pixel trung bình tăng từ 0,9831 lên 0,9882 và F1-max trung bình tăng từ 0,8022 lên 0,8588. Các trung bình có trọng số bằng nhau giữa sáu cặp lớp/backbone.

Bank nhỏ giải thích một phần chênh lệch AUROC ảnh. Kết quả giữ bank cố định cho thấy tập ứng viên lớn hơn cũng có tác động, nhưng hiệu ứng nhỏ hơn và thay đổi theo lớp. Với cấu hình mới, P95 điểm thô của ảnh chuẩn giảm trung bình 17,29%, còn trung vị điểm ảnh lỗi giảm 11,01% so với lượt gốc. Sự dịch chuyển này phù hợp với giả thuyết rằng bank nhỏ cho điểm cao trên một số ảnh chuẩn. Thí nghiệm chưa gắn nhãn những mẫu patch hiếm cụ thể.

Mặc định mới dùng tối đa 262.144 ứng viên và `coreset_ratio = 8384 / 262144`. So với giới hạn 65.536 tại cùng kích thước bank, phương án này cải thiện năm trong sáu cặp và tăng AUROC ảnh trung bình thêm 1,79 điểm phần trăm. PCB2 R18 là ngoại lệ, với 0,9312 ở giới hạn 65.536 và 0,9193 ở giới hạn 262.144. Mức đỉnh cấp phát cao nhất là 1.850,01 MiB trong ablation. [Kết quả ablation](../../evaluation/reports/anomaly_visa_ablation.json) · [Lượt đánh giá ban đầu](../../evaluation/reports/anomaly_visa_baseline.json)

Chênh lệch còn lại có thể đến từ cách tính điểm cấp ảnh. SmartAOI dùng điểm patch cao nhất, còn bài báo PatchCore cân lại điểm này bằng các láng giềng trong bank. Một đối chứng tiếp theo có thể giữ nguyên bank, tiền xử lý và bản đồ pixel, rồi thay riêng cách tính điểm cấp ảnh. [Bài báo PatchCore, phương trình 7](https://arxiv.org/abs/2106.08265)

## API tích hợp

- `scripts/download_visa.py` tải và kiểm tra tập PCB. `vision/anomaly/` cài đặt mô hình, hiệu chuẩn, lưu/nạp và adapter. `evaluation/anomaly_eval_visa.py` ghi số liệu vào `evaluation/reports/anomaly_visa.json`, các ảnh phủ vào `docs/reports/assets/` và artifact vào `models/`. `tests/test_anomaly.py` kiểm tra các trường hợp tổng hợp và hai ảnh VisA. [Giấy phép dữ liệu và trọng số](../DATASETS_AND_LICENSES.md)
- `FeatureBackbone(name="resnet18", *, weights="DEFAULT", device="auto", amp=False)` tạo bộ trích đặc trưng. Dùng `weights=None` để kiểm thử ngoại tuyến.
- `PatchCore(backbone, image_size=256, coreset_ratio=8384/262144, k=1, *, candidate_limit=262144)` và `PaDiM(backbone, d=100, image_size=256)` đều có `fit(images)`, `predict(image)` và `predict_batch(images)`. Ảnh vào là BGR `uint8` và kết quả suy luận gồm điểm thô cùng bản đồ `float32`.
- `normal_score_calibration(scores)` tính độ phân tán và các ngưỡng từ điểm ảnh chuẩn. `save_artifact(path, model, *, threshold, normalization_stats, train_info, calibration=None)` lưu backbone, tham số đã fit và thống kê hiệu chuẩn nếu có. `read_artifact(path, device="auto")` đọc cả thống kê, còn `load_artifact(path, device="auto")` trả về mô hình, ngưỡng và phiên bản có mã băm. Inspector nạp các tensor trong artifact để chạy độc lập với tập VisA và kho trọng số.
- `AnomalyInspector.from_artifact(path, device="auto", *, pixel_threshold=0.5, min_area=20)` nạp mô hình cho SmartAOI. Gọi `warmup()` trước khi dùng `inspect(image, context)`. Lỗi ảnh hoặc suy luận tạo `InspectorOutput(ok=False)` với mã lỗi phù hợp.

## Ngưỡng vận hành

### Recipe Phase 7 và phép đo DecisionEngine

Bốn recipe VisA dùng cùng quy tắc hiệu chuẩn đã chốt trước khi chạy suy luận trên test. Script tái lập phần ảnh chuẩn được giữ lại từ split train chính thức theo seed của artifact, rồi tính điểm batch một ảnh bằng mô hình đã fit. Artifact lưu số mẫu, trung vị, MAD, độ phân tán, p90 và p99. Công thức độ phân tán là `1.4826 × MAD`. Khi MAD quá nhỏ, script dùng IQR chia `1.349` và áp sàn số học.

Điểm cấp ảnh và bản đồ dùng `sigmoid((điểm thô − p90) / độ phân tán)`. REVIEW bắt đầu ở p90 của ảnh chuẩn, tương ứng `0.5`, để đưa đuôi trên của phân bố chuẩn đi kiểm tra. FAIL bắt đầu ở `p99 + 0.5 × độ phân tán` để dành khoảng đệm trên đuôi chuẩn trước khi tự động loại bo. Recipe đặt ngưỡng xác nhận vùng lỗi bằng ngưỡng FAIL chuẩn hóa tương ứng. Mọi giá trị này dùng riêng ảnh chuẩn giữ lại từ train. Ngưỡng F1-max và FRR ở recall mục tiêu trong các bảng trước là thống kê chọn trên test phục vụ so sánh mô hình.

```bash
.venv/bin/python -m evaluation.anomaly_line_operating_point --calibrate
set -o pipefail
.venv/bin/python -m app.cli demo --line visa --units 16 --cycle 0.6 2>&1 | tee /tmp/smartaoi-visa-line.log
.venv/bin/python -m evaluation.anomaly_line_operating_point --demo-log /tmp/smartaoi-visa-line.log
```

Nếu fit lại model bằng `evaluation.anomaly_eval_visa`, chạy lại `--calibrate` để đồng bộ recipe với điểm batch một ảnh của artifact mới. Inspector vẫn nạp được artifact cũ thiếu thống kê, với phép chuẩn hóa theo tỷ lệ đã lưu trong phiên bản trước.

Mỗi lớp dùng 91 ảnh chuẩn giữ lại với seed 42. Bảng ngưỡng hiển thị giá trị đến sáu chữ số thập phân. Recipe và JSON lưu đầy đủ độ chính xác. [Thống kê từng lớp, khóa `classes.*.calibration`](../../evaluation/reports/anomaly_line_operating_point.json)

| Lớp | REVIEW thô | FAIL thô | REVIEW chuẩn hóa | FAIL chuẩn hóa |
|---|---:|---:|---:|---:|
| PCB1 | 13.628802 | 14.177748 | 0.500000 | 0.713039 |
| PCB2 | 1.594673 | 1.938026 | 0.500000 | 0.998970 |
| PCB3 | 14.422421 | 16.466467 | 0.500000 | 0.963288 |
| PCB4 | 13.128427 | 14.040129 | 0.500000 | 0.835385 |

Trên split test chính thức, script chạy `AnomalyInspector` và chuyển cả điểm ảnh lẫn các vùng lỗi vào `DecisionEngine.decide` với quy tắc recipe tương ứng. Tỷ lệ lọt lỗi là số bo lỗi PASS chia cho số bo lỗi. Tỷ lệ loại nhầm là số bo chuẩn FAIL chia cho số bo chuẩn. Hai tỷ lệ REVIEW và tự quyết ở lượt đầu lần lượt đếm REVIEW và PASS + FAIL trên tổng số bo.

| Lớp | Bo chuẩn P / R / F | Bo lỗi P / R / F | Lọt lỗi | Loại nhầm | REVIEW | Tự quyết lượt đầu |
|---|---:|---:|---:|---:|---:|---:|
| PCB1 | 85 / 3 / 12 | 12 / 7 / 81 | 12.00% | 12.00% | 5.00% | 95.00% |
| PCB2 | 94 / 4 / 2 | 20 / 36 / 44 | 20.00% | 2.00% | 20.00% | 80.00% |
| PCB3 | 91 / 10 / 0 | 22 / 36 / 42 | 22.00% | 0.00% | 22.89% | 77.11% |
| PCB4 | 87 / 9 / 5 | 2 / 2 / 96 | 2.00% | 4.95% | 5.47% | 94.53% |

Tỷ lệ lọt lỗi trên split test từ 2% đến 22% tùy lớp. Đây là đánh đổi đo được khi giảm tải REVIEW. Dữ liệu thẩm định có nhãn của dây chuyền cần xác nhận tỷ lệ lọt lỗi và loại nhầm theo mã bo trước khi cho phép PASS hoặc FAIL tự động. [Ma trận và tỷ lệ, khóa `classes`](../../evaluation/reports/anomaly_line_operating_point.json)

### Demo qua PLC và camera mô phỏng

Ghép kết quả in từ CLI với nhãn trong manifest PCB1 theo serial của từng bo. Mẫu demo gồm ảnh thật từ cùng split test VisA được phát qua camera mô phỏng.

| Nhãn thật | PASS | REVIEW | FAIL |
|---|---:|---:|---:|
| Bo chuẩn | 8 | 0 | 1 |
| Bo lỗi | 1 | 2 | 4 |

Demo trả 9 PASS, 2 REVIEW và 5 FAIL, với 0 timeout PLC. Tỷ lệ tự quyết là 87.5%. Có một bo lỗi PASS và một bo chuẩn FAIL trong mẫu demo. [Kết quả từng bo và tổng kết CLI, khóa `demo`](../../evaluation/reports/anomaly_line_operating_point.json)

### Phép đo trước Phase 7

Lượt trước dùng phép chuẩn hóa theo tỷ lệ `clip(0.5 * score / T, 0, 1)` với ngưỡng REVIEW và FAIL lần lượt là `0.40` và `0.60`. Bảng sau ghi các điểm vận hành cấp ảnh của lượt đó.

| Lớp | Artifact | T | Recall / FRR ở REVIEW hoặc FAIL | Recall / FRR ở FAIL |
|---|---|---:|---:|---:|
| PCB1 | `patchcore_visa_pcb1.pt` | 13.7674 | 100% / 100.00% | 52% / 1.00% |
| PCB2 | `patchcore_visa_pcb2.pt` | 1.6589 | 100% / 100.00% | 41% / 2.00% |
| PCB3 | `patchcore_visa_pcb3.pt` | 14.7356 | 100% / 100.00% | 32% / 0.00% |
| PCB4 | `patchcore_visa_pcb4.pt` | 13.3227 | 100% / 100.00% | 72% / 0.00% |

Ở lượt trước, ngưỡng REVIEW cấp ảnh chuyển toàn bộ bo chuẩn trên test vào REVIEW hoặc FAIL. [Số liệu các ngưỡng trước Phase 7](../../evaluation/reports/anomaly_visa.json)

## Phân tích lỗi

### Artifact theo mặc định mới

Ảnh phủ liệt kê dưới đây được chọn ở ngưỡng hiệu chuẩn. Đường trắng đánh dấu biên mask gốc. Màu nóng biểu thị điểm pixel cao sau chuẩn hóa.

- PCB1 PatchCore WRN. [chuẩn nhận đúng 0952.JPG](assets/anomaly_expanded_pcb1_patchcore_wide_resnet50_2_tn.jpg) · [lỗi phát hiện 046.JPG](assets/anomaly_expanded_pcb1_patchcore_wide_resnet50_2_tp.jpg) · [bỏ sót 076.JPG](assets/anomaly_expanded_pcb1_patchcore_wide_resnet50_2_fn.jpg) · [báo nhầm 0694.JPG](assets/anomaly_expanded_pcb1_patchcore_wide_resnet50_2_fp.jpg)
- PCB2 PatchCore R18. [chuẩn nhận đúng 0457.JPG](assets/anomaly_expanded_pcb2_patchcore_resnet18_tn.jpg) · [lỗi phát hiện 013.JPG](assets/anomaly_expanded_pcb2_patchcore_resnet18_tp.jpg) · [bỏ sót 051.JPG](assets/anomaly_expanded_pcb2_patchcore_resnet18_fn.jpg) · [báo nhầm 0011.JPG](assets/anomaly_expanded_pcb2_patchcore_resnet18_fp.jpg)
- PCB3 PatchCore WRN. [chuẩn nhận đúng 0972.JPG](assets/anomaly_expanded_pcb3_patchcore_wide_resnet50_2_tn.jpg) · [lỗi phát hiện 001.JPG](assets/anomaly_expanded_pcb3_patchcore_wide_resnet50_2_tp.jpg) · [bỏ sót 022.JPG](assets/anomaly_expanded_pcb3_patchcore_wide_resnet50_2_fn.jpg) · [báo nhầm 0363.JPG](assets/anomaly_expanded_pcb3_patchcore_wide_resnet50_2_fp.jpg)
- PCB4 PatchCore WRN. [chuẩn nhận đúng 0457.JPG](assets/anomaly_expanded_pcb4_patchcore_wide_resnet50_2_tn.jpg) · [lỗi phát hiện 036.JPG](assets/anomaly_expanded_pcb4_patchcore_wide_resnet50_2_tp.jpg) · [bỏ sót 072.JPG](assets/anomaly_expanded_pcb4_patchcore_wide_resnet50_2_fn.jpg) · [báo nhầm 0320.JPG](assets/anomaly_expanded_pcb4_patchcore_wide_resnet50_2_fp.jpg)

### Ví dụ từ lượt gốc

Với mỗi artifact được chọn, ảnh phủ gồm bo tốt được nhận đúng ở giữa phân bố điểm, ca phát hiện có điểm cao nhất, ca bỏ sót có điểm thấp nhất và ca báo nhầm có điểm cao nhất, tính tại `T`. Đường trắng đánh dấu biên mask gốc. Màu nóng biểu thị điểm pixel cao sau chuẩn hóa.

- PCB1 `060.JPG` có mask nhỏ giữa các đường mạch phía trên cụm chân cắm. Bản đồ ở vùng đó yếu. Ca báo nhầm `0730.JPG` nổi bật trên nền phía dưới bên phải ngoài bo. [Bỏ sót](assets/anomaly_pcb1_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb1_patchcore_wide_resnet50_2_fp.jpg)
- PCB2 `050.JPG` có mask dọc một chân cắm mảnh và bản đồ phản hồi yếu trên chân đó. Ca báo nhầm `0011.JPG` có điểm nóng trên nền bên phải bo. [Bỏ sót](assets/anomaly_pcb2_patchcore_resnet18_fn.jpg) · [Báo nhầm](assets/anomaly_pcb2_patchcore_resnet18_fp.jpg)
- PCB3 `068.JPG` có mask hẹp ở mép trên của đầu nối, trên một vùng điểm thấp. Ở ca báo nhầm `0958.JPG`, bản đồ tăng điểm quanh các vệt trên nền bên trái và bên dưới đầu nối. [Bỏ sót](assets/anomaly_pcb3_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb3_patchcore_wide_resnet50_2_fp.jpg)
- PCB4 `072.JPG` có mask nhỏ trên linh kiện ở nửa phải, tại vùng phản hồi yếu. Điểm nóng trong ảnh báo nhầm `0688.JPG` trùng với một vệt nhỏ trên nền bên trái cổng USB. [Bỏ sót](assets/anomaly_pcb4_patchcore_wide_resnet50_2_fn.jpg) · [Báo nhầm](assets/anomaly_pcb4_patchcore_wide_resnet50_2_fp.jpg)

Xem thêm ảnh bo chuẩn được nhận đúng và ảnh lỗi được phát hiện. [PCB1 chuẩn](assets/anomaly_pcb1_patchcore_wide_resnet50_2_tn.jpg) · [PCB1 lỗi](assets/anomaly_pcb1_patchcore_wide_resnet50_2_tp.jpg) · [PCB2 chuẩn](assets/anomaly_pcb2_patchcore_resnet18_tn.jpg) · [PCB2 lỗi](assets/anomaly_pcb2_patchcore_resnet18_tp.jpg) · [PCB3 chuẩn](assets/anomaly_pcb3_patchcore_wide_resnet50_2_tn.jpg) · [PCB3 lỗi](assets/anomaly_pcb3_patchcore_wide_resnet50_2_tp.jpg) · [PCB4 chuẩn](assets/anomaly_pcb4_patchcore_wide_resnet50_2_tn.jpg) · [PCB4 lỗi](assets/anomaly_pcb4_patchcore_wide_resnet50_2_tp.jpg)

## Giới hạn

VisA là ảnh bo lắp ráp công khai. Ánh sáng, góc nhìn, độ phóng đại và gá giữ khác với mỗi trạm SMT. Thu ảnh golden theo từng mã sản phẩm, phiên bản bo và trường nhìn, rồi hiệu chuẩn lại trên ảnh chuẩn của trạm. Dùng một tập xác nhận có lỗi đã phân loại để kiểm tra tỷ lệ bỏ sót và tỷ lệ giữ bo chuẩn trước khi áp dụng ngưỡng tự động. Thu nhỏ toàn bộ ảnh làm mất chi tiết chân linh kiện, còn Gaussian có thể làm lan vùng nổi bật. [AWS Open Data](https://registry.opendata.aws/visa/)
