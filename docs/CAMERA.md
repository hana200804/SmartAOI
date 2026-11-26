# Nguồn ảnh camera

Mọi adapter triển khai `CameraSource` với `open()`, `grab(timeout_s=2.0)`, `close()`, `state` và `info`. Ảnh trả về là `Frame` với mảng BGR `uint8`. Luồng hữu hạn trả `None` khi đã đọc hết và chuyển sang `END_OF_STREAM`. Lỗi ảnh, lỗi thiết bị và hết thời gian chờ được chuyển thành ngoại lệ để luồng kiểm tra xử lý an toàn.

| Loại cho `create_source(kind, **kwargs)` | Adapter | Cách dùng |
|---|---|---|
| `file` | `FileSource(path)` | Đọc một ảnh qua `np.fromfile` và `cv2.imdecode`, hỗ trợ đường dẫn Unicode. |
| `folder` | `FolderSource(dir, pattern="*.jpg\|*.png\|*.bmp", loop=False, sort="name")` | Đọc theo tên hoặc thời gian sửa đổi (`sort="mtime"`). Mỗi tệp hỏng tiêu thụ một vị trí và phát sinh `ImageInvalidError`. |
| `video` | `VideoSource(uri, loop=False, ...)` | Đọc đường dẫn tệp cục bộ hoặc URI `file://` cục bộ theo thứ tự trong luồng riêng, lặp lại nếu bật `loop`. |
| `webcam`, `rtsp` | `VideoSource(uri, ...)` | Chỉ số webcam dạng số hoặc chuỗi số. Tên `rtsp` trong factory dùng cho nguồn mạng, gồm RTSP, RTSPS, HTTP và HTTPS khi FFmpeg hỗ trợ. Giữ khung mới nhất và thử kết nối lại theo backoff lũy thừa sau nhiều lần đọc lỗi liên tiếp. |
| `sim` | `DatasetConveyorSource(items, seed=0, loop=False, p_timeout=0, p_corrupt=0, p_disconnect=0)` | Xáo danh sách có thể tái lập theo seed. Mỗi sản phẩm có tối đa một lỗi được tiêm và vẫn được tiêu thụ khi lỗi xảy ra. |
| `genicam` | `GenICamSource(cti_path=None, device_id=None)` | Khung tích hợp dành cho thiết bị công nghiệp. `open()` báo `CameraError` kèm thông tin chẩn đoán. |

`CameraInfo.simulated` và `Frame.metadata["simulated"]` đánh dấu ảnh tệp, thư mục, video và replay dataset là mô phỏng. Webcam, nguồn mạng và GenICam có `simulated=False`. Khi tạo `InspectionContext`, bên gọi chuyển cờ mô phỏng và metadata của sản phẩm để kết quả lưu DB và hiển thị HMI có đúng nguồn gốc.

`items_from_deeppcb(pcbdata_dir, split="test")` đọc manifest của split, cặp `_test.jpg` / `_temp.jpg` và nhãn `group…/…_not/….txt`. Metadata bao gồm `fov_id`, `golden_path`, `product_code`, `serial_number` và `ground_truth`. Mỗi mục trong `ground_truth["boxes"]` chứa các trường `x1`, `y1`, `x2`, `y2`, `type` theo nhãn DeepPCB. `items_from_folder(dir)` dùng tên tệp làm FOV và serial.

## Lấy ảnh trong ứng dụng

`FrameGrabber(source, maxsize=4, fps_limit=None, …)` thu ảnh trong luồng nền và loại khung cũ nhất khi đầy. Dùng `start()`, `get()` và `snapshot_stats()` để hiển thị ảnh xem trước. `get()` mặc định trả về ngay. `stop()` gửi tín hiệu dừng ngay, còn `stop(join_timeout_s=...)` chờ luồng kết thúc trong thời gian chỉ định. Callback `on_state(state)` và `on_error(exc)` chạy trong luồng grabber. GUI có thể chuyển thông báo về luồng giao diện bằng Qt signal.

Khi gắn ảnh vào một `PART_ID`, callback kiểm tra nên lấy ảnh mới theo trigger qua `CameraSource.grab()` hoặc dùng cơ chế đồng bộ trigger của camera. Hàng đợi preview có thể bỏ ảnh khi đầy. Với webcam và nguồn mạng, timeout của `grab` giới hạn thời gian người gọi chờ. Nếu driver đang kẹt bên trong OpenCV, luồng đọc giữ quyền sở hữu thiết bị cho tới khi lệnh native trả về.

## An toàn

`create_source("video", ...)` chỉ nhận nguồn tệp cục bộ. Với URI có thông tin đăng nhập, `redact_uri()` thay phần `user:password@` bằng `***@` trước khi tạo ID nguồn hoặc thông báo lỗi. Frame từ nguồn mạng để trống `path`. Adapter gửi URI đầy đủ qua pipe cho tiến trình thu ảnh riêng và chặn log native của tiến trình đó, kể cả khi bật chế độ chẩn đoán OpenCV.

## Tích hợp GigE Vision hoặc USB3 Vision

Để hoàn thiện `GenICamSource`, dùng GenTL Producer của nhà cung cấp và cấu hình đường dẫn `.cti`. Khởi tạo Harvesters trong `open()`, nạp producer, liệt kê thiết bị, chọn theo serial hoặc ID ổn định rồi khởi động thu ảnh. Đọc buffer với deadline, sao chép dữ liệu trước khi trả buffer về SDK, chuyển pixel format Mono/Bayer/RGB thành BGR và phát `Frame`. Dừng thu, giải phóng buffer và hủy acquisition/Harvester trong `close()`. Phần cứng, Harvesters và producer GenTL chưa được xác minh trong nguyên mẫu này.

Cố định camera, ống kính và khoảng cách làm việc. Chọn trường nhìn đủ phủ vùng kiểm tra và kiểm tra độ phân giải quang học trên vùng nhỏ nhất cần phát hiện. Dùng chiếu sáng khuếch tán hoặc góc thấp tùy bề mặt PCB, cố định phơi sáng và gain sau khi lấy ảnh mẫu. Với băng tải, đồng bộ trigger phần cứng với cảm biến vị trí và đèn strobe, xác nhận độ trễ và nhòe chuyển động tại tốc độ vận hành trước khi dùng kết quả kiểm tra.

```bash
.venv/bin/python -m pytest -q tests/test_camera.py tests/test_grabber.py
```
