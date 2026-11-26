# Quyết định kiểm tra DeepPCB với Golden và YOLO

## Quy tắc chạy demo

Demo mặc định `deeppcb_demo` dùng Golden-only và chạy với dữ liệu demo đã dựng mà không cần tệp ONNX. Trong lần đo sơ bộ, hai cấu hình có cùng tỷ lệ lọt lỗi, còn YOLO tăng số mẫu tốt bị loại hoặc cần xem lại. Tệp ONNX được lưu cục bộ và được Git bỏ qua. Recipe `deeppcb_golden_yolo` cung cấp cấu hình để chủ động chọn YOLO cho đối chứng hoặc kiểm tra ảnh riêng.

Cả hai recipe dùng chung thiết lập căn chỉnh `orb`, ROI, ngưỡng bỏ qua `0,25` và ngưỡng xác nhận Golden `0,60`. Recipe `deeppcb_golden_yolo` yêu cầu cả Golden và YOLO11n `official` khi xét `PASS`. Quy tắc xác nhận theo nguồn dùng ngưỡng chung cho các recipe chưa khai báo ngưỡng riêng. Cơ sở dữ liệu áp dụng cùng ngưỡng khi đếm phát hiện đã xác nhận.

Detector đọc `models/deeppcb_yolo11n_official.onnx` và chuyển các phát hiện từ `0,60` lên cho bộ quyết định. Phát hiện từ `0,60` đến dưới `0,80` là bằng chứng để chuyển sang `REVIEW`. Từ `0,80`, phát hiện được xác nhận và cho `FAIL` với cả sáu lớp `open`, `short`, `mousebite`, `spur`, `spurious_copper` và `pin_hole`. `FAIL` từ Golden vẫn có ưu tiên khi YOLO đưa thêm bằng chứng `REVIEW`. Ngưỡng xác nhận lấy từ lần chọn trên validation. Cận dưới của dải `REVIEW` là lựa chọn của recipe, chưa được tối ưu theo một mục tiêu vận hành. [JSON chọn ngưỡng](../../evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json)

Khi chọn `deeppcb_golden_yolo` mà thiếu tệp ONNX, factory gắn trạng thái không khả dụng cho detector và báo đường dẫn tệp trong log, trang mô hình và lý do kết quả. Lỗi hệ thống chuyển ảnh sang `REVIEW`. Nếu thiếu đầu ra Golden, kết quả cũng là `REVIEW` dù detector chạy được.

## Chạy đánh giá

```bash
.venv/bin/python -m evaluation.decision_line_deeppcb
```

Script nạp hai recipe `deeppcb_demo` và `deeppcb_golden_yolo` theo tên, đọc `PCBData/test.txt` và phát lại từng ảnh có nhãn lỗi cùng ảnh mẫu tốt nguyên gốc. Hai cấu hình chạy qua cùng factory và `InspectionPipeline`, dùng chung thư viện ảnh mẫu tạm dựng theo tên FOV của demo. Các lượt chạy được gắn `simulated=True`. [Script](../../evaluation/decision_line_deeppcb.py) · [JSON kết quả](../../evaluation/reports/decision_line_deeppcb.json)

Tỷ lệ lọt lỗi là phần ảnh lỗi có kết quả `PASS`. Tỷ lệ loại oan là phần mẫu tốt có kết quả `FAIL`. Tỷ lệ `REVIEW` chung tính trên toàn bộ ảnh lỗi và mẫu tốt. Tỷ lệ `REVIEW` theo nhóm dùng số ảnh trong nhóm làm mẫu số.

## Kết quả sơ bộ

**Chờ coordinator chạy phép đo cuối với hai recipe và mã căn chỉnh đã chốt.** Bảng dưới đây lấy từ lần đo đã hoàn tất bằng phiên bản trước của script, khi hai cấu hình được dựng từ một recipe. Lần đo sử dụng 500 ảnh lỗi và 500 mẫu tốt. [JSON đo sơ bộ](../../evaluation/reports/decision_line_deeppcb.json)

| Cấu hình | Ảnh lỗi PASS / FAIL / REVIEW | Mẫu tốt PASS / FAIL / REVIEW | Lọt lỗi | Loại oan | REVIEW chung |
|---|---:|---:|---:|---:|---:|
| Golden | 0 / 374 / 126 | 498 / 0 / 2 | 0% | 0% | 12,8% |
| Golden + YOLO | 0 / 374 / 126 | 418 / 20 / 62 | 0% | 4% | 18,8% |

Ở lần đo sơ bộ, tỷ lệ lọt lỗi giữ ở 0%. Dải điểm YOLO dành cho `REVIEW` làm 60 mẫu tốt chuyển từ `PASS` sang `REVIEW`, chiếm 12% mẫu tốt. Tổng tỷ lệ `REVIEW` của mẫu tốt tăng từ 0,4% lên 12,4%. Cả hai cấu hình ghi nhận lỗi hệ thống ở 126 ảnh lỗi và 2 mẫu tốt. [Các lượt chuyển quyết định và lỗi hệ thống](../../evaluation/reports/decision_line_deeppcb.json)

## Giới hạn

Ảnh tốt trong phép đo chính là các mẫu tham chiếu theo FOV. Tỷ lệ loại oan của Golden vì thế có thể thấp hơn khi chụp lại bo tốt với sai khác về ánh sáng, góc, vị trí hoặc thiết bị. Phép đo lấy quyết định theo ảnh. Một ảnh lỗi có thể bị chặn nhờ một phát hiện trong khi các lỗi khác trên cùng ảnh vẫn bị bỏ sót. Kết quả theo hộp và theo nhóm thiết kế giữ riêng được trình bày trong báo cáo detector. [Đánh giá detector](DETECTION_EVAL.md)
