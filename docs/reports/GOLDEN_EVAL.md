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
