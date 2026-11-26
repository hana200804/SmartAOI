# Golden Sample và phát hiện bất thường trên bo lắp ráp VisA

## Dữ liệu và cách chạy

Đánh giá PCB1–PCB4 trên split một lớp `split_csv/1cls.csv` chính thức của VisA. Tập train chỉ có ảnh normal. Tập test gồm ảnh normal, ảnh bất thường và mask theo pixel cho các ảnh bất thường. Ảnh mẫu, lựa chọn điểm và ngưỡng đều được xây dựng trước khi chấm test. [VisA và split chính thức](https://github.com/amazon-science/spot-diff)

```bash
.venv/bin/python -m evaluation.golden_eval_visa
.venv/bin/python -m pytest -q tests/test_preprocessing.py tests/test_alignment.py tests/test_golden.py tests/test_golden_visa.py
.venv/bin/ruff check evaluation/golden_eval_visa.py tests/test_golden_visa.py
.venv/bin/ruff format --check evaluation/golden_eval_visa.py tests/test_golden_visa.py
```

Kết quả Golden Sample lấy từ lệnh đầu tiên. Kết quả PatchCore và PaDiM lấy từ lần chạy `.venv/bin/python -m evaluation.anomaly_eval_visa` của W4. Cả hai báo cáo lưu tham số, split và số liệu riêng từng loại bo. [JSON Golden Sample](../../evaluation/reports/golden_visa.json) · [JSON W4](../../evaluation/reports/anomaly_visa.json) · [Báo cáo W4](ANOMALY_EVAL.md)

Dùng `--limit 16` để chạy thử với tập con. Lần chạy thử ghi `golden_visa_quick.json` và bỏ qua khâu xuất ảnh minh họa.

## Phương pháp Golden Sample

- Xáo thứ tự ảnh train theo seed 42 và giữ riêng 10% ảnh normal để hiệu chỉnh, làm tròn lên. Mỗi loại bo dùng 15 ảnh từ phần train còn lại, gồm ảnh tham chiếu và các ảnh căn thành công về ảnh tham chiếu. Ảnh mẫu là trung vị BGR sau căn. Pixel nằm ngoài phần ảnh warp được điền từ ảnh tham chiếu trước khi lấy trung vị.
- Ảnh làm việc có cạnh dài 512 px, theo tỷ lệ khung của ảnh tham chiếu. Chương trình ưu tiên hướng 0° hoặc 180° theo điểm so khớp thô, rồi dùng `align()` với ORB, tinh chỉnh ECC và đường dự phòng của SmartAOI. Bước căn chỉnh dùng ảnh làm mờ để giảm nhiễu nền. Bản đồ sai khác vẫn được tính từ ảnh màu sau warp.
- ROI là hình chữ nhật quanh vùng nền mạch xanh dương lớn nhất của ảnh mẫu và có lề để giữ phần chân linh kiện. ROI được giao với vùng quan sát hợp lệ sau warp. Mỗi ảnh được tính ba điểm là trung bình chênh lệch màu sau dải dung sai cạnh, diện tích vùng chênh lệch liên thông lớn nhất chia cho diện tích ROI, và suy giảm SSIM trung bình. Bản đồ pixel dùng độ chênh lệch màu sau dung sai cạnh.
- Chọn cách tính điểm theo tỷ lệ loại nhầm thấp nhất trong kiểm định chéo trên tập normal hiệu chỉnh. Nếu bằng nhau, ưu tiên theo thứ tự ba điểm ở trên. Ngưỡng khóa cuối là biên điểm thấp nhất vẫn giữ tỷ lệ loại nhầm thực nghiệm trên ảnh normal hiệu chỉnh ở mức tối đa 5%, với quy tắc điểm vượt ngưỡng mới bị gắn cờ. Chọn điểm bằng normal đo độ ổn định trước biến thiên bình thường, nên không xác nhận được độ nhạy với lỗi.
- Lỗi căn chỉnh luôn chuyển sang kiểm tra lại. AUROC và F1-max mức ảnh trên toàn test xếp lỗi căn chỉnh cao hơn mọi điểm phát hiện để phản ánh thao tác giữ bo, đồng thời JSON có số liệu riêng chỉ tính ảnh căn được. F1-max quét nhãn test để mô tả mức tốt nhất có thể đạt, còn recall/FRR vận hành dùng duy nhất ngưỡng đã khóa trên tập hiệu chỉnh. JSON cũng ghi recall của riêng điểm phát hiện, bỏ phần giữ bo do lỗi căn chỉnh.
- Pixel AUROC lấy mẫu đều tối đa 8.192 pixel mỗi ảnh trên lưới ảnh gốc từ các ảnh căn được. Bản đồ pixel được chiếu về tọa độ đầu vào, vùng ngoài ROI nhận điểm 0. JSON có thêm AUROC chỉ trong vùng ROI quan sát được để thấy ảnh hưởng của nền. Độ trễ CPU đo từng ảnh sau giải mã JPEG, gồm resize, thử hướng, căn chỉnh, tính ba điểm và chiếu ngược bản đồ. Phần đọc mask, lấy mẫu pixel và ghi ảnh minh họa nằm ngoài thời gian này.

## Kết quả Golden Sample

Lần chạy đầy đủ mất 245,85 giây trên CPU. Mỗi loại bo dùng 15 ảnh dựng mẫu và 91 ảnh normal hiệu chỉnh. Cả bốn ngưỡng khóa đều có FRR 4,40% trên tập hiệu chỉnh. Trên test, FRR dao động từ 2,97% đến 6,00%. [Ngưỡng, ma trận nhầm lẫn và số lần lỗi căn chỉnh](../../evaluation/reports/golden_visa.json)

| Bo | Test normal / bất thường | Điểm đã chọn | AUROC ảnh | F1-max | Recall / FRR test | Pixel AUROC toàn ảnh / trong ROI | Lỗi căn normal / bất thường | CPU trung bình / P95 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCB1 | 100 / 100 | Vùng lớn nhất | 0,8012 | 0,7718 | 34% / 3,00% | 0,9230 / 0,8792 | 1 / 18 | 199,70 / 344,96 ms |
| PCB2 | 100 / 100 | Chênh lệch trung bình | 0,9342 | 0,8533 | 75% / 6,00% | 0,9002 / 0,8528 | 0 / 0 | 195,45 / 277,52 ms |
| PCB3 | 101 / 100 | Vùng lớn nhất | 0,8089 | 0,7692 | 26% / 5,94% | 0,9005 / 0,8878 | 0 / 7 | 211,08 / 391,83 ms |
| PCB4 | 101 / 100 | Vùng lớn nhất | 0,8157 | 0,8174 | 6% / 2,97% | 0,9051 / 0,8333 | 0 / 0 | 170,17 / 241,67 ms |

Tỷ lệ lỗi căn chỉnh là 9,50% ở PCB1 và 3,48% ở PCB3. Log của cả hai lớp thường ghi tương quan ảnh thấp, đỉnh so khớp mẫu không rõ hoặc tín hiệu phase yếu. Khi chỉ tính bo bất thường được đánh dấu bởi điểm phát hiện ở ngưỡng đã khóa, recall của PCB1 là 16% và của PCB3 là 19%. Các ca giữ bo do lỗi căn chỉnh giải thích phần chênh lệch với recall trong bảng. PCB4 căn được toàn bộ test nhưng recall chỉ đạt 6% ở ngưỡng normal, cho thấy giới hạn của điểm vùng lớn nhất ở ngưỡng vận hành. [Kết quả từng bo và lý do từ chối căn](../../evaluation/reports/golden_visa.json)

## So sánh với PatchCore và PaDiM

W4 dùng cùng split một lớp, cùng seed và cùng quy tắc giữ 10% train normal để hiệu chỉnh. W4 dùng đặc trưng từ backbone tiền huấn luyện và fit trên phần train còn lại, trong khi Golden Sample lấy một tập nhỏ để tạo ảnh mẫu. Ngưỡng W4 dùng phân vị 95 trên normal hiệu chỉnh. Cách tính điểm, kích thước đầu vào, số luồng CPU và phạm vi phép đo độ trễ khác nhau. So sánh độ trễ dưới đây là kết quả của hai cấu hình chạy đã ghi nhận.

| AUROC mức ảnh | Golden Sample | PatchCore ResNet-18 | PaDiM ResNet-18 | PatchCore Wide ResNet-50-2 |
| --- | ---: | ---: | ---: | ---: |
| PCB1 | 0,8012 | 0,8766 | 0,8651 | 0,9082 |
| PCB2 | 0,9342 | 0,8377 | 0,7817 | 0,8253 |
| PCB3 | 0,8089 | 0,8286 | 0,7071 | 0,8714 |
| PCB4 | 0,8157 | 0,9743 | 0,9464 | 0,9806 |
| Trung bình bốn loại bo | 0,8400 | 0,8793 | 0,8251 | 0,8964 |

| Trung bình bốn loại bo | Golden Sample | PatchCore ResNet-18 | PaDiM ResNet-18 | PatchCore Wide ResNet-50-2 |
| --- | ---: | ---: | ---: | ---: |
| F1-max mức ảnh | 0,8029 | 0,8294 | 0,8003 | 0,8392 |
| Pixel AUROC toàn ảnh | 0,9072 | 0,9830 | 0,9783 | 0,9812 |
| Recall test tại ngưỡng normal | 35,25% | 62,75% | 54,75% | 64,75% |
| FRR test tại ngưỡng normal | 4,48% | 8,21% | 10,94% | 8,72% |
| Độ trễ CPU trung bình mỗi ảnh | 194,10 ms | 44,56 ms | 41,54 ms | 189,75 ms |

Golden Sample dẫn đầu AUROC ảnh trên PCB2. PatchCore Wide ResNet-50-2 dẫn đầu ở ba loại bo còn lại. Kết quả pixel của W4 dùng đầy đủ test, còn Golden Sample chỉ chấm pixel của ảnh căn được. Recall và FRR trong bảng là các cặp điểm vận hành đã đo ở từng pipeline, với FRR test khác nhau. Trên cấu hình VisA này, đường cổ điển có căn chỉnh chậm hơn hai biến thể ResNet-18 và gần với PatchCore Wide ResNet-50-2 ở độ trễ CPU trung bình. [JSON Golden Sample](../../evaluation/reports/golden_visa.json) · [JSON W4](../../evaluation/reports/anomaly_visa.json)

## Ảnh minh họa

Các ví dụ là ảnh đã căn được gần trung vị điểm trong từng nhóm nhãn của PCB1 và PCB3. Màu nóng biểu diễn chênh lệch cục bộ, đường xanh bao vùng chấm và đường trắng bao mask bất thường do VisA cung cấp. Hình đã được thu nhỏ và phủ lớp chênh lệch bằng SmartAOI. Nguồn ảnh gốc là dữ liệu VisA của Amazon Science, Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang và Onkar Dabeer. [Nguồn dữ liệu](https://registry.opendata.aws/visa/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Loại bo | Normal | Bất thường |
| --- | --- | --- |
| PCB1 | ![PCB1 normal có lớp phủ chênh lệch](assets/golden_visa_pcb1_normal.jpg) | ![PCB1 bất thường có lớp phủ và viền mask](assets/golden_visa_pcb1_defect.jpg) |
| PCB3 | ![PCB3 normal có lớp phủ chênh lệch](assets/golden_visa_pcb3_normal.jpg) | ![PCB3 bất thường có lớp phủ và viền mask](assets/golden_visa_pcb3_defect.jpg) |

Ảnh normal PCB1 vẫn có sai khác dọc mép đầu dò. Trên ảnh bất thường PCB3, điểm nóng xuất hiện gần vùng mask bên trái và ở cụm linh kiện giữa bo. Đường ROI cũng cắt một phần chân cắm và linh kiện chìa ra ngoài mép PCB3, cho thấy giới hạn của vùng kiểm tra suy ra từ nền mạch.

## Ý nghĩa đối với AOI

Một homography toàn bo xử lý khác biệt tư thế trên mặt phẳng. Linh kiện có chiều cao, bóng đổ và phản xạ có thể thay đổi khác nhau tùy vị trí và góc chiếu sáng. Chênh lệch điểm ảnh vì thế có thể xuất hiện cả ở ảnh normal. Dung sai vị trí của linh kiện và phần vùng ít đặc trưng cũng làm tăng sai khác hoặc giảm độ tin cậy của căn chỉnh. Ảnh mẫu trung vị giữ phần ổn định qua các ảnh nhưng có thể làm mờ các chi tiết dịch chuyển nhỏ. Đặc trưng patch học sẵn có khả năng chịu một phần biến thiên về màu và kết cấu cục bộ, trong khi vẫn dựa vào dữ liệu fit để mô tả normal.

Golden Sample cung cấp bản đồ sai khác có thể đối chiếu trực tiếp với ảnh mẫu, vùng nghi lỗi và phép căn chỉnh. Phương pháp dùng ảnh normal để tạo mẫu và hiệu chỉnh, không cần nhãn lỗi hoặc trọng số mạng. ROI tìm theo màu nền mạch phù hợp với bốn thiết kế được đo. Bo có màu khác cần vùng kiểm tra được cấu hình. Với đồ gá và ánh sáng ổn định, giảm hoặc bỏ công đoạn căn lại có thể giảm chi phí xử lý. Khi ảnh được hiệu chuẩn thang đo, biên và tọa độ hình học còn hỗ trợ kiểm tra kích thước theo dung sai kỹ thuật. VisA ở đây chỉ đánh giá phát hiện bất thường trên ảnh và pixel. Độ chính xác đo kích thước và tốc độ của cấu hình đồ gá cố định chưa được đo.
