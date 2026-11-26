# Đánh giá Golden Sample trên DeepPCB

## Phương pháp

Inspector kiểm tra ảnh BGR `uint8`, lấy ảnh mẫu theo FOV và căn chỉnh về hệ tọa độ ảnh mẫu. ORB và AKAZE dùng khoảng cách Hamming, phép thử tỉ số Lowe và RANSAC để ước lượng homography, sau đó có thể tinh chỉnh bằng ECC. Nếu căn chỉnh theo đặc trưng thất bại, inspector thử so khớp mẫu có đỉnh tương quan rõ. Bước dự phòng cuối dùng phase correlation trên ảnh xám làm mờ để khởi tạo ECC, sau các kiểm tra độ phân bố kết cấu, độ mạnh và phạm vi dịch chuyển. Kết quả ECC dự phòng phải qua kiểm tra hình học, độ phủ và tương quan.

Trên ảnh xám đã lọc Gaussian, inspector dùng cực đại và cực tiểu cục bộ của mẫu trong cửa sổ vuông bán kính `ROI.edge_tolerance_px`. Ảnh kiểm tra sáng hơn cực đại tạo bằng chứng `extra_material`. Ảnh kiểm tra tối hơn cực tiểu tạo bằng chứng `missing_material`. Hai bản đồ được đặt ngưỡng riêng và kết hợp với điều kiện SSIM cục bộ thấp hơn ngưỡng. Sau mở và đóng hình thái học theo từng cực tính, inspector bỏ đường bao nhỏ và đưa hộp sát đường bao về tọa độ đầu vào. Bản đồ hiển thị vẫn biểu diễn chênh lệch tuyệt đối sau lọc Gaussian. [Bài báo SSIM của Wang và cộng sự](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf)

Inspector tạo mặt nạ độ phủ bằng cùng homography và bỏ thêm rìa cần cho cửa sổ lọc Gaussian, SSIM và dung sai cạnh. Vùng thiếu dữ liệu không tham gia tính điểm SSIM hay tạo đường bao. Mỗi ROI cấu hình cần ít nhất 90% diện tích sử dụng được theo hằng `MIN_ROI_COVERAGE`. Phần diện tích có dữ liệu của từng ROI được ghi vào `extra["roi_coverage"]`. ROI dưới ngưỡng làm inspector trả `ok=False` với lỗi căn chỉnh.

Điểm tin cậy là trung bình của `mean_tolerance_diff / 255` và `1 - mean_ssim`, giới hạn trên ở 1. Đây là điểm heuristic, chưa hiệu chuẩn thành xác suất. Khi tính chỉ số theo cực tính, short, spur và copper thuộc nhóm thừa, còn open, mousebite và pin-hole thuộc nhóm thiếu. Quy tắc của inspector gán cực tính theo độ sáng, nên trên vùng ảnh DeepPCB có đường đồng tối, cực tính dự đoán có thể trái với nhãn vật liệu. Recall theo nhãn gốc chỉ đo khả năng định vị. [Định nghĩa nhãn DeepPCB](https://github.com/tangsanli5201/DeepPCB#image-annotation)

## Nguyên nhân điểm thấp ở lần đo trước

Chẩn đoán của coordinator bằng `diag.py` dùng phép XOR và thành phần liên thông đã chỉ ra hai nguyên nhân. Hộp nhãn DeepPCB thường chừa lề quanh khuyết tật nhỏ, nên hộp dự đoán có thể định vị đúng tâm mà vẫn trượt ngưỡng IoU. Sai lệch hình học còn lại quanh cạnh đường mạch và JPEG tạo thêm nhiều vùng chênh lệch. Thử nghiệm giãn hộp và sau đó thêm dải dung sai cạnh đã giúp phân biệt hai hiệu ứng trong chẩn đoán. Bảng kết quả dưới đây lấy số từ script đánh giá chính của repo.

## Cách chạy

Chạy từ thư mục gốc dự án.

```bash
.venv/bin/python -m evaluation.golden_eval_deeppcb
.venv/bin/python -m pytest -q tests/test_preprocessing.py tests/test_alignment.py tests/test_golden.py
.venv/bin/ruff check vision/preprocessing vision/alignment vision/golden evaluation/golden_eval_deeppcb.py evaluation/common_metrics.py tests/test_preprocessing.py tests/test_alignment.py tests/test_golden.py
.venv/bin/ruff format --check vision/preprocessing vision/alignment vision/golden evaluation/golden_eval_deeppcb.py evaluation/common_metrics.py tests/test_preprocessing.py tests/test_alignment.py tests/test_golden.py
```

Dùng `--limit N` để giới hạn mỗi split cho lần chạy nhanh. Báo cáo nhanh mặc định được ghi vào `evaluation/reports/golden_deeppcb_quick.json`. Bảng so sánh dùng hai lần chạy đầy đủ của `evaluation/golden_eval_deeppcb.py` bằng lệnh đầu tiên ở trên. Kết quả bản ban đầu được lưu riêng trước khi cập nhật inspector. [JSON bản ban đầu](../../evaluation/reports/golden_deeppcb_baseline.json) · [JSON bản đo lại](../../evaluation/reports/golden_deeppcb.json)

## Thiết lập đánh giá

Lưới thử ngưỡng chênh lệch, bán kính dung sai cạnh, diện tích đường bao nhỏ nhất và kernel hình thái học trên trainval. Các kích thước hộp tối thiểu ứng viên được suy ra từ trung vị kích thước nhãn trainval. Script khóa bộ tham số đạt F1 cao nhất theo quy ước hộp nhãn, ưu tiên ít dương tính giả rồi đến cỡ hộp tối thiểu nhỏ hơn nếu hòa. Mỗi cặp test được xử lý với `alignment="none"` để dùng ảnh đã căn của tác giả, và với `alignment="orb"` để đo ảnh hưởng khi căn lại. Nếu ORB không căn được, các nhãn trên ảnh đó vẫn được tính vào mẫu số.

Ba cách chấm dùng cùng một tập phát hiện trong mỗi chế độ căn chỉnh.

- **Hộp sát khuyết tật** dùng hộp từ inspector, ghép một-một theo IoU giảm dần và yêu cầu IoU > 0,33. Bảng chính bỏ qua nhãn khi ghép hộp.
- **Hộp theo quy ước nhãn** mở rộng bản sao của từng hộp quanh tâm đến kích thước tối thiểu đã khóa trên trainval rồi áp cùng quy tắc IoU. Bước này chỉ phục vụ so sánh với nhãn chừa lề.
- **Tỷ lệ trúng theo tâm** đếm riêng tỷ lệ hộp nhãn chứa ít nhất một tâm phát hiện và tỷ lệ tâm phát hiện nằm trong ít nhất một hộp nhãn. Mỗi hộp chỉ được đếm một lần về phía chỉ số tương ứng.

Độ trễ đo trong `inspect()` với thư viện mẫu chưa nạp, gồm căn chỉnh nếu có và tạo bản đồ chênh lệch. Giải mã ảnh đầu vào và dựng inspector nằm ngoài độ trễ này. [Giao thức DeepPCB gốc](https://github.com/tangsanli5201/DeepPCB#benchmarks)

Hai phép đo bổ sung dùng cùng mẫu test và seed với bản ban đầu. Phép đo độ vững đo sai số bốn góc sau khi cố khôi phục phép quay, tịnh tiến và đổi tỉ lệ đã biết. Phép đo loại nhầm dùng **ảnh tốt mô phỏng bằng nhiễu tổng hợp**, gồm biến đổi hình học nhẹ, đổi sáng và tương phản, thêm nhiễu Gaussian. Một ảnh bị loại khi có phát hiện hoặc inspector trả lỗi hệ thống. Phép đối chứng giữ mọi tham số và cách căn chỉnh, rồi chỉ tắt dung sai cạnh trên cùng ảnh mô phỏng.

## Kết quả đo

Lần đo lại mất **486,12 giây** trên CPU với một luồng OpenCV. Trên 1.000 cặp trainval, trung vị kích thước nhãn là 35 × 33 px. Cấu hình được chọn dùng ngưỡng chênh lệch 95, dung sai 2 px, diện tích tối thiểu 6 px², kernel hình thái 3 × 3, SSIM 0,80 và hộp chấm tối thiểu 40 × 40 px. Với các tham số khác giữ nguyên trên trainval, bật dung sai giảm số dương tính giả theo quy ước hộp từ 17.995 xuống 1.575, đồng thời giảm recall từ 97,265% xuống 94,340%. [Lưới trainval và kết quả test](../../evaluation/reports/golden_deeppcb.json)

Trên 500 cặp test, hai phép chấm bằng IoU cho kết quả dưới đây. Số liệu theo cực tính, nhãn gốc và bo nằm trong JSON. [JSON bản ban đầu](../../evaluation/reports/golden_deeppcb_baseline.json) · [JSON bản đo lại](../../evaluation/reports/golden_deeppcb.json)

| Cách chấm | Căn chỉnh | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hộp sát, bản ban đầu | `none` | 444 | 21.166 | 2.696 | 2,055% | 14,140% | 3,588% |
| Hộp sát, bản mới | `none` | 129 | 3.596 | 3.011 | 3,463% | 4,108% | 3,758% |
| Hộp sát, bản mới | `orb` | 196 | 2.981 | 2.944 | 6,169% | 6,242% | 6,205% |
| Hộp theo quy ước nhãn, bản mới | `none` | 2.940 | 785 | 200 | 78,926% | 93,631% | 85,652% |
| Hộp theo quy ước nhãn, bản mới | `orb` | 2.931 | 246 | 209 | 92,257% | 93,344% | 92,797% |

| Chỉ số theo tâm trên hộp sát | `none` | `orb` |
| --- | ---: | ---: |
| Hộp nhãn chứa ít nhất một tâm | 2.950 / 3.140 (93,949%) | 2.936 / 3.140 (93,503%) |
| Tâm phát hiện nằm trong ít nhất một hộp nhãn | 3.009 / 3.725 (80,779%) | 2.985 / 3.177 (93,957%) |

Căn lại bằng ORB giảm dương tính giả theo quy ước nhãn từ 785 xuống 246. Recall giảm nhẹ, và 6 ảnh bị từ chối căn chỉnh. Độ trễ trung bình tăng từ 13,13 lên 208,73 ms mỗi ảnh. Trong 494 ảnh căn được, ORB tinh chỉnh ECC được dùng cho 438 ảnh, ORB giữ nguyên cho 2 ảnh, so khớp mẫu cho 33 ảnh và phase correlation kết hợp ECC cho 21 ảnh. Kết quả phù hợp với việc căn lại giúp xử lý sai lệch còn lại trên những cặp đã được tác giả căn sẵn, với chi phí xử lý và nguy cơ từ chối ảnh.

## Độ vững căn chỉnh và loại nhầm

| Phép đo tổng hợp | Bản ban đầu | Bản mới |
| --- | ---: | ---: |
| Sai số lớn nhất trong bốn góc ≤ 1,5 px | 88 / 100 | 88 / 100 |
| Từ chối căn chỉnh / biến đổi trả về vượt 1,5 px | 4 / 8 | 3 / 9 |
| P95 sai số góc lớn nhất trên các biến đổi trả về | 2,237 px | 2,345 px |
| Loại nhầm ảnh tốt mô phỏng | 35 / 100 | 3 / 100 |
| Ảnh tốt có phát hiện giả / ảnh tốt có lỗi căn chỉnh | 31 / 4 | 1 / 2 |

Các ca bị từ chối ở bản ban đầu thiếu descriptor, thiếu cặp điểm hoặc có inlier tập trung một vùng. So khớp mẫu cũng gặp đỉnh tương quan mơ hồ hoặc thiếu kết cấu. Dữ liệu này phù hợp với ảnh nhị phân có vùng ít đặc trưng hoặc hoa văn lặp. Bước ECC dự phòng mới trả thêm một biến đổi nhưng ca này vẫn vượt ngưỡng sai số góc. ORB tinh chỉnh ECC đạt ngưỡng trên 85 trong 93 biến đổi do nó trả về. ORB giữ nguyên đạt ngưỡng trong cả 3 lần được dùng. Phép đo cho thấy dự phòng phase correlation kết hợp ECC có ích cho độ phủ trên cặp test thực, đồng thời tỷ lệ đạt chuẩn hình học trong phép thử tổng hợp vẫn giữ nguyên.

Phần lớn ảnh loại nhầm ở bản ban đầu có phát hiện giả. Với cấu hình mới đã khóa, tắt dung sai cạnh trên cùng 100 ảnh tổng hợp vẫn cho 1 ảnh có phát hiện giả và 2 ảnh có lỗi căn chỉnh. Do đó dữ liệu tổng hợp này chưa cho thấy dung sai cạnh riêng lẻ làm giảm tỷ lệ loại nhầm. Mức giảm giữa hai bản đi kèm thay đổi cả ngưỡng phát hiện, hình thái học và đường dự phòng căn chỉnh. [Hai phép đo tổng hợp, bản ban đầu](../../evaluation/reports/golden_deeppcb_baseline.json) · [Bản mới và đối chứng](../../evaluation/reports/golden_deeppcb.json)

## Kiểm tra độc lập sau căn chỉnh

Sau kiểm tra hình học, độ phủ và tương quan, inspector theo dõi các điểm góc Shi–Tomasi của ảnh mẫu trên ảnh xám đã căn chỉnh bằng Lucas–Kanade hai chiều. RANSAC dùng các điểm theo dõi nhất quán và phân bố trên bo để ước lượng chuyển động dư. Inspector loại ứng viên khi sai lệch góc do chuyển động dư vượt ngưỡng sau khi cộng sai số khớp điểm. Với vùng ảnh ít điểm, kết quả dựa vào các bước kiểm tra hình học, độ phủ và tương quan đã có.

Ở chế độ ORB hoặc AKAZE, khi ứng viên có chuyển động dư, inspector có thể thử lại bằng phép đồng dạng gồm tịnh tiến, xoay và co giãn đều, hoặc dùng ứng viên đặc trưng trước bước ECC. Biến đổi dự phòng cần có kết cấu đủ để kiểm tra lại và vượt qua các ngưỡng kiểm tra. Nếu vẫn không xác nhận được một biến đổi sau khi bác ứng viên ban đầu, inspector trả `ALIGNMENT_FAILED` và recipe demo đưa ảnh tới `REVIEW`.

Thư viện ảnh mẫu dùng lại ảnh xám, điểm kiểm tra cấu trúc và descriptor theo ảnh mẫu của FOV. Inspector dùng lại ảnh xám đã warp ở bước kiểm tra tương quan. Với ứng viên đặc trưng cho ảnh xám trùng từng pixel với mẫu, bước tinh chỉnh ECC được bỏ qua.

Lần đo này khóa tham số phát hiện từ báo cáo hiện có. Lệnh dưới đây chạy cùng script đánh giá với mã căn chỉnh và inspector của phiên bản trước trong thư mục tạm, rồi chạy trên mã hiện tại. Script ghép các mẫu tổng hợp theo thứ tự cố định và ghi số ca bản trước sai bị chặn, được căn đúng, hoặc vẫn sai. [Tham số và kết quả trước đợt thay đổi](../../evaluation/reports/golden_deeppcb.json)

```bash
baseline_dir=$(mktemp -d /tmp/smartaoi-w1-baseline.XXXXXX)
git archive 2be473702764571f59eaaa11494942c300d43d54 core vision/preprocessing vision/alignment vision/golden vision/__init__.py evaluation/common_metrics.py evaluation/__init__.py |
  tar -x -C "$baseline_dir"
cp evaluation/golden_eval_deeppcb.py "$baseline_dir/evaluation/golden_eval_deeppcb.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$baseline_dir" \
  .venv/bin/python -P -m evaluation.golden_eval_deeppcb \
  --dataset "$PWD/datasets/raw/deeppcb/PCBData" \
  --locked-from evaluation/reports/golden_deeppcb.json \
  --output evaluation/reports/golden_deeppcb_before_alignment_guard.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m evaluation.golden_eval_deeppcb \
  --locked-from evaluation/reports/golden_deeppcb.json \
  --compare-to evaluation/reports/golden_deeppcb_before_alignment_guard.json \
  --output evaluation/reports/golden_deeppcb_after_alignment_guard.json
```

| Phép đo với ORB | Trước | Sau |
| --- | ---: | ---: |
| Mẫu tổng hợp có sai số góc tối đa ≤ 1,5 px | 88 / 100 | 96 / 100 |
| Mẫu tổng hợp trả biến đổi vượt 1,5 px | 9 / 100 | 1 / 100 |
| Mẫu tổng hợp kết thúc bằng lỗi căn chỉnh | 3 / 100 | 3 / 100 |
| Bo tốt mô phỏng bị loại nhầm | 3 / 100 | 3 / 100 |
| Bo test có lỗi và qua inspector mà không có phát hiện (escape) | 0 / 500 | 0 / 500 |
| Bo test có lỗi với ít nhất một phát hiện | 494 / 500 | 491 / 500 |
| Bo test có lỗi căn chỉnh | 6 / 500 | 9 / 500 |
| Hộp sát, TP / FP / FN | 196 / 2.981 / 2.944 | 196 / 2.967 / 2.944 |
| Hộp theo quy ước nhãn, TP / FP / FN | 2.931 / 246 / 209 | 2.917 / 246 / 223 |

Đối chiếu từng mẫu cho thấy phép kiểm tra phát hiện 8 trong 9 ứng viên sai trước đây và phép đồng dạng căn lại đúng cả 8. Không ca nào trong 9 ca cũ kết thúc bằng lỗi căn chỉnh. Một ca vẫn trả biến đổi vượt ngưỡng. Trong 88 ca đạt ngưỡng trước đây, phép kiểm tra loại nhầm 0 ca và không làm ca nào vượt ngưỡng. Trên tập test, thêm 3 bo lỗi có `ALIGNMENT_FAILED`. Recipe demo sẽ đưa các ảnh có mã này tới `REVIEW`. Độ phủ phát hiện theo quy ước hộp nhãn giảm, trong khi số escape và số bo tốt bị loại nhầm giữ nguyên. [JSON trước](../../evaluation/reports/golden_deeppcb_before_alignment_guard.json) · [JSON sau](../../evaluation/reports/golden_deeppcb_after_alignment_guard.json)

Ca còn sót là nhiễu mô phỏng trên mẫu `13000206_test.jpg`. Phương pháp `phase+ecc` trả về sai số góc tối đa 5,992 px và vùng có kết cấu chưa cung cấp đủ điểm để xác nhận chuyển động dư. [Chi tiết từng mẫu mô phỏng](../../evaluation/reports/golden_deeppcb_after_alignment_guard.json)

Bản thử có thêm quy tắc bác biến đổi phối cảnh khi thiếu điểm cấu trúc. Quy tắc này làm tăng số lỗi căn chỉnh trên tập test và số ca loại nhầm trên ảnh tốt mô phỏng, nên đã được bỏ. Bản thử chạy lại cùng lệnh đánh giá và khóa cùng bộ tham số ở trên. [JSON của bản thử](../../evaluation/reports/golden_deeppcb_strict_alignment_trial.json)

### Độ trễ trên dây chuyền mô phỏng

Điều phối viên chạy hai lượt `benchmarks.e2e_latency` trên máy rảnh, chỉ dùng CPU và cùng recipe `deeppcb_demo` chỉ bật Golden. Lượt trước dùng mã `2be4737`. Lượt sau có cả kiểm tra cấu trúc và tối ưu ECC. Các phân vị dưới đây được tính lại từ 100 dòng đo sau 5 mẫu khởi động trong mỗi JSON. [E2E Golden trước](../../benchmarks/reports/e2e_latency_golden_only_before.json) · [E2E Golden sau tối ưu](../../benchmarks/reports/e2e_latency_golden_only_optimized.json)

| Chỉ số | Trước P50 / P95 (ms) | Sau tối ưu P50 / P95 (ms) |
| --- | ---: | ---: |
| Golden inspector (`inspector_ms.golden`) | 107,4 / 204,2 | 97,7 / 215,5 |
| Từ lúc thu ảnh đến lúc có kết quả (`acquisition_to_result`) | 141,3 / 233,0 | 119,2 / 238,0 |

Kết quả từng bo giống nhau ở hai lượt. Trong 100 mẫu đo có 65 `PASS`, 32 `FAIL` và 3 `REVIEW`. Tính cả khởi động, hai lượt đều có 67 `PASS`, 35 `FAIL` và 3 `REVIEW`. [E2E Golden trước](../../benchmarks/reports/e2e_latency_golden_only_before.json) · [E2E Golden sau tối ưu](../../benchmarks/reports/e2e_latency_golden_only_optimized.json)

**Mục 2 của roadmap đạt một phần.** Trung vị Golden giảm khoảng 10 ms dù bản sau có thêm kiểm tra cấu trúc. P95 chưa cải thiện và dao động trong khoảng 204–216 ms giữa hai lượt. P95 từ lúc thu ảnh đến lúc có kết quả cũng tăng. [E2E Golden trước](../../benchmarks/reports/e2e_latency_golden_only_before.json) · [E2E Golden sau tối ưu](../../benchmarks/reports/e2e_latency_golden_only_optimized.json)

Hai lượt Golden-only thay thế nhóm báo cáo E2E cũ có 30 mẫu. Hai báo cáo cũ trước và sau khi thêm kiểm tra cấu trúc bật detector, còn báo cáo tối ưu cũ chỉ bật Golden. [Báo cáo cũ trước](../../benchmarks/reports/e2e_latency_golden_before.json) · [Báo cáo cũ sau](../../benchmarks/reports/e2e_latency_golden_after.json) · [Báo cáo tối ưu cũ](../../benchmarks/reports/e2e_latency_golden_optimized.json)

```bash
baseline_align=$(mktemp -d /tmp/smartaoi-w1-e2e-before.XXXXXX)
git archive 2be473702764571f59eaaa11494942c300d43d54 vision/__init__.py vision/alignment vision/golden |
  tar -x -C "$baseline_align"
ln -s "$PWD"/vision/{anomaly,detection,ocr,preprocessing} "$baseline_align/vision/"
PYTHONPATH="$baseline_align:$PWD" .venv/bin/python -P -m benchmarks.e2e_latency \
  --case deeppcb --samples 100 --warmup-units 5 \
  --output benchmarks/reports/e2e_latency_golden_only_before.json
.venv/bin/python -m benchmarks.e2e_latency \
  --case deeppcb --samples 100 --warmup-units 5 \
  --output benchmarks/reports/e2e_latency_golden_only_optimized.json
```

#### Tối ưu và đo từng khâu trên CPU

Với ứng viên đặc trưng gần đồng nhất và chỉ có chênh lệch cục bộ nhỏ, ECC thử căn chỉnh ở 75% kích thước ảnh với giới hạn ba vòng lặp. Biến đổi chỉ được dùng khi vượt các kiểm tra hình học, tương quan và sai số điểm đặc trưng ở kích thước gốc, đồng thời phép kiểm tra Lucas–Kanade đầy đủ xác nhận sai số dư ở góc không quá 0,6 px. ECC ở kích thước gốc xử lý các ứng viên còn lại. Inspector cũng dùng lại mặt nạ độ phủ từ bước căn chỉnh và dùng lại bộ nhớ trung gian trong SSIM.

Script dưới đây xây dựng inspector từ cùng recipe và đọc cùng luồng camera mô phỏng với E2E. Script đo thời gian CPU của từng khâu trên một luồng OpenCV và loại các mẫu khởi động. Lượt trước tối ưu dùng bản sao mã Golden có kiểm tra cấu trúc `golden-cv-1.2` qua `guard_overlay`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$guard_overlay:$PWD" \
  .venv/bin/python -P -m evaluation.golden_profile_demo --clock thread \
  --output evaluation/reports/golden_profile_demo_before.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m evaluation.golden_profile_demo --clock thread \
  --output evaluation/reports/golden_profile_demo_optimized.json
```

| Khâu | Trước tối ưu P50/P95 (ms CPU) | Sau tối ưu P50/P95 (ms CPU) |
| --- | ---: | ---: |
| Toàn bộ Golden inspector | 179,28 / 250,88 | 151,54 / 225,21 |
| Tìm và ghép đặc trưng ORB | 23,98 / 36,41 | 25,57 / 42,36 |
| Tinh chỉnh ECC | 114,28 / 161,73 | 80,00 / 170,77 |
| Kiểm tra cấu trúc Lucas–Kanade | 2,37 / 20,42 | 2,83 / 21,44 |
| Tính bản đồ chênh lệch | 0,34 / 0,71 | 0,32 / 0,74 |
| SSIM | 10,03 / 17,90 | 7,47 / 16,16 |
| Trích xuất phát hiện | 1,18 / 2,56 | 1,12 / 2,56 |

ECC vẫn chiếm phần lớn thời gian CPU. ECC thu nhỏ được dùng ở 13/30 khung hình. Số phát hiện và mã lỗi từng khung giữ nguyên. Kết quả phản ánh chi phí tính toán của inspector trên luồng mô phỏng. [JSON đo trước](../../evaluation/reports/golden_profile_demo_before.json) · [JSON đo bản tối ưu](../../evaluation/reports/golden_profile_demo_optimized.json)

Lượt đánh giá DeepPCB của bản tối ưu giữ nguyên tất cả chỉ số phát hiện trên tập test so với bản có kiểm tra cấu trúc. Phép kiểm tra vẫn phát hiện và căn sửa 8/9 ứng viên sai, không loại nhầm ca nào trong 88 ca đạt trước đây và vẫn còn một ca vượt ngưỡng. Escape giữ ở 0/500, số bo tốt mô phỏng bị loại nhầm giữ ở 3/100. [JSON có kiểm tra cấu trúc](../../evaluation/reports/golden_deeppcb_after_alignment_guard.json) · [JSON sau tối ưu](../../evaluation/reports/golden_deeppcb_after_latency_optimization.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m evaluation.golden_eval_deeppcb \
  --locked-from evaluation/reports/golden_deeppcb.json \
  --compare-to evaluation/reports/golden_deeppcb_before_alignment_guard.json \
  --output evaluation/reports/golden_deeppcb_after_latency_optimization.json
```

## Phân tích lỗi và giới hạn

- Với `none`, một nhãn open trong `90100009_test.jpg` có IoU tốt nhất 0,028 khi dùng hộp sát. Trên toàn test, tỷ lệ trúng theo tâm cao cùng recall hộp sát thấp cho thấy ảnh hưởng của lề nhãn.
- Trong `13000208_test.jpg` với `orb`, một hộp copper ghép đúng vị trí với IoU 0,449 nhưng vùng phát hiện tối hơn mẫu, nên inspector dự đoán `missing_material`.
- DeepPCB đã căn chỉnh và nhị phân hóa. Phần lớn lỗi được chèn nhân tạo. Dải dung sai có thể bỏ qua khuyết tật hẹp sát cạnh đường mạch, còn các ngưỡng căn chỉnh có thể chấp nhận một số biến đổi sai lệch. Việc xác nhận trên bo tốt, bo lỗi và dung sai của dây chuyền thật còn bỏ ngỏ. [Mô tả dữ liệu DeepPCB](https://github.com/tangsanli5201/DeepPCB#dataset-description)

## Tệp và API

| Tệp mới | API chính |
| --- | --- |
| `vision/preprocessing/image_io.py` | `load_image(path) -> np.ndarray`, `validate_image(img, expected_wh=None) -> None`, `save_image(path, img) -> None` |
| `vision/preprocessing/filters.py` | `to_gray(image)`, `gaussian_denoise(gray)` |
| `vision/alignment/registration.py` | `align(image, golden, method="orb", **params) -> AlignmentResult`, `map_bbox_to_image(bbox_in_golden, H_image_to_golden) -> BBox` |
| `vision/golden/ssim.py` | `ssim(image, golden) -> tuple[float, np.ndarray]` |
| `vision/golden/library.py` | `GoldenLibrary(default_golden_path=None, library_dir=None)`, `get(fov_id) -> np.ndarray` |
| `vision/golden/inspector.py` | `GoldenSampleInspector(library, rois, alignment="orb", **params)`, `from_recipe(recipe, root)`, `inspect(image, context) -> InspectorOutput`, `version` |
| `evaluation/golden_eval_deeppcb.py`, `evaluation/common_metrics.py` | CLI đánh giá, đọc split và nhãn, phép đo IoU và ghép hộp |
| `tests/test_preprocessing.py`, `tests/test_alignment.py`, `tests/test_golden.py` | Kiểm thử ảnh, căn chỉnh, inspector và mẫu DeepPCB |
| `evaluation/reports/golden_deeppcb.json`, `evaluation/reports/golden_deeppcb_baseline.json`, `docs/reports/GOLDEN_EVAL.md` | Dữ liệu đo lại, kết quả gốc và phân tích |
