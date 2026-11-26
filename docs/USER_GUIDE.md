# Hướng dẫn vận hành SmartAOI

Hướng dẫn dùng giao diện tiếng Việt để chạy dây chuyền mô phỏng, đọc bằng chứng và truy xuất sản phẩm. Sau khi chuẩn bị môi trường và dữ liệu, mở ứng dụng từ thư mục gốc. [Hướng dẫn cài đặt](INSTALL.md)

```bash
.venv/bin/python -m app.gui.main --lang vi
```

Khi chạy demo, giao diện hiển thị **MÔ PHỎNG**. Camera đọc ảnh dataset, băng tải phát sản phẩm và PLC trao đổi tín hiệu qua bộ mô phỏng. Kết quả có cờ mô phỏng trong cơ sở dữ liệu.

## Tổng quan

Xem tình trạng trạm, các lượt kiểm tra gần đây và tỷ lệ theo kết luận. Kiểm tra dây chuyền đang hoạt động và nguồn dữ liệu trước khi đọc KPI. Các lượt đã lưu vẫn có thể xuất hiện khi dây chuyền đã dừng.

![Trang Tổng quan với trạng thái, KPI và kết quả gần đây](../assets/screenshots/01_overview_vi.png)

## Kiểm tra trực tiếp

1. Mở **Kiểm tra trực tiếp**, chọn **DeepPCB · PCB trần** trong **Dây chuyền mô phỏng**. Chọn **VisA · PCB lắp ráp** khi đã chuẩn bị dữ liệu và model PatchCore cho PCB1.
2. Chọn chu kỳ và bấm **Bắt đầu**. Theo dõi mã sản phẩm, sê-ri, kết luận và lý do. Mặc định có thể để xác suất lỗi ở giá trị không tiêm lỗi. Dùng xác suất lỗi để quan sát đường xử lý sự cố mô phỏng.
3. Bật **Hộp lỗi** hoặc **Bản đồ nhiệt** khi có bằng chứng tương ứng. Chọn một lượt trong **Kết quả gần đây** để xem lại, rồi bấm **Về ảnh mới nhất** để theo dõi tiếp.
4. Bấm **Dừng** khi kết thúc. Mở **Lịch sử** để kiểm tra các lượt đã lưu.

Để kiểm tra riêng một ảnh, sử dụng **Mở ảnh…**. Nếu recipe cần ảnh mẫu theo trường nhìn, nhập FOV tương ứng với thư viện ảnh mẫu hoặc dùng tên ảnh đúng quy ước mà GUI nhận diện.

![Trang Kiểm tra trực tiếp với ảnh, hộp lỗi và kết luận của dây chuyền mô phỏng](../assets/screenshots/02_live_vi.png)

## Kiểm tra hàng loạt

Chọn một bộ demo hoặc **Thư mục cục bộ**, sau đó chọn công thức và bấm **Bắt đầu**. Với ảnh ngoài dataset, đối chiếu kích thước ảnh, FOV và ảnh mẫu với công thức trước khi chạy. Xem tiến độ và bảng kết quả của đợt đang chạy. **Dừng** yêu cầu kết thúc sau ảnh hiện tại. **Xuất CSV…** ghi bảng kết quả của đợt đang hiển thị.

![Trang Kiểm tra hàng loạt với lựa chọn nguồn và bảng tiến độ](../assets/screenshots/03_batch_vi.png)

## Lịch sử và xét duyệt

1. Trong **Lịch sử**, lọc theo thời gian, ca, sản phẩm, kết luận hoặc số sê-ri rồi chọn một dòng. Xem **Ảnh kiểm tra** và **Chi tiết** để đối chiếu vùng lỗi, mã lỗi, phiên bản công thức/model và lý do.
2. Dùng **Mọi lượt kiểm tra của sê-ri này** để xem các lượt trước của cùng sản phẩm. Khi ảnh gốc không được lưu theo chính sách, dùng ảnh kết quả khả dụng và thông tin trong **Chi tiết**.
3. Với dòng `REVIEW`, chọn kết luận trong khu vực xét duyệt, ghi nhận xét về bằng chứng đã kiểm tra và bấm **Lưu xét duyệt**. Lượt tự động và xét duyệt được lưu riêng. Giao diện chặn xét duyệt thành `PASS` khi có lỗi hệ thống.
4. Dùng **Xuất CSV** hoặc **Xuất Excel** để lưu kết quả phù hợp với bộ lọc hiện tại. Định dạng Excel có thêm tổng hợp và Pareto.

| Kết luận | Cách đọc |
| --- | --- |
| `PASS` | Phép kiểm tra đáp ứng quy tắc trong công thức hiện tại. |
| `FAIL` | Kết quả vi phạm quy tắc lỗi hoặc công thức yêu cầu giữ bo khi có lỗi hệ thống. Đọc lý do để xác định nguyên nhân. |
| `REVIEW` | Giữ sản phẩm để xem lại. Nguyên nhân có thể là bằng chứng gần ngưỡng, thiếu sê-ri bắt buộc, lỗi căn chỉnh, thiếu model hoặc sự cố hệ thống. Kiểm tra ảnh và log để quyết định bước xử lý. |

![Trang Lịch sử với bộ lọc, ảnh lượt kiểm tra và nút truy xuất sê-ri](../assets/screenshots/04_history_vi.png)

## Phân tích chất lượng

Chọn khoảng ngày và các bộ lọc cần so sánh. Dùng xu hướng kết luận theo thời gian, Pareto loại lỗi và phân bố độ trễ để xác định nhóm cần điều tra. Đối chiếu với **Lịch sử** để xem từng sản phẩm. **Xuất Excel** lưu KPI và Pareto của bộ lọc hiện tại. Dùng nút xuất trong **Lịch sử** khi cần cả bản ghi từng lượt.

![Trang Phân tích chất lượng với biểu đồ xu hướng, Pareto và độ trễ](../assets/screenshots/05_analytics_vi.png)

## Công thức kiểm tra và ROI

1. Chọn công thức cho loại bo đang kiểm tra. Trong **Cấu hình**, đối chiếu ảnh mẫu hoặc thư viện theo FOV, bộ kiểm tra được bật, đường dẫn model và quy tắc kết luận.
2. Mở **Vùng kiểm tra (ROI)**, bấm **Vẽ vùng mới** và kéo hình chữ nhật trên ảnh mẫu. Để sửa một ROI, chọn vùng, nhập tọa độ và kích thước theo pixel, rồi bấm **Cập nhật vùng**. Đặt tên riêng cho vùng và kiểm tra vùng quan trọng, trạng thái bật cùng dung sai. Nếu dùng OCR, chọn tên vùng nhãn tương ứng ở cấu hình bộ đọc.
3. Chọn mức tăng phiên bản, lưu thay đổi và **Kích hoạt** phiên bản vừa lưu khi cần áp dụng ngay. Đối chiếu **Lịch sử phiên bản** để biết cấu hình đã lưu trước đó. Chạy lại một nhóm ảnh đã biết nhãn để xem ảnh hưởng của ngưỡng hoặc ROI.

![Trang Công thức kiểm tra với ảnh mẫu và vùng ROI](../assets/screenshots/06_recipes_vi.png)

## Quản lý model

Đối chiếu phiên bản, trạng thái và đường dẫn model được recipe sử dụng. Danh sách tệp model ghi dung lượng, thời điểm sửa đổi và mã băm. Chọn báo cáo đánh giá hoặc benchmark và bấm **Mở JSON đã chọn** để xem chỉ số đã đo. Khi model không có sẵn, kiểm tra đường dẫn trong công thức và chính sách `REVIEW` hoặc `FAIL` đang áp dụng.

![Trang Quản lý model hiển thị trạng thái, tệp và báo cáo JSON](../assets/screenshots/07_models_vi.png)

## Camera

Đối chiếu **Nguồn đang sử dụng** với **Nguồn đã cấu hình**. Có thể chọn tệp ảnh, thư mục, video, webcam, luồng mạng hoặc nguồn mô phỏng. Dùng **Thử nguồn** để xem ảnh nhận được và độ trễ lấy ảnh, rồi **Lưu cấu hình** nếu muốn ghi lại lựa chọn. Demo trực tiếp dùng danh sách ảnh của dây chuyền mô phỏng đã chọn.

![Trang Camera với cấu hình nguồn và ảnh xem trước](../assets/screenshots/08_camera_vi.png)

## PLC

Khi đang chạy mô phỏng, xem kết nối, thanh ghi trực tiếp và dòng thời gian bắt tay theo mã sản phẩm. Dùng các trạng thái kích hoạt, kiểm tra, ghi kết quả và xác nhận để xác định khâu chậm hoặc đã dừng. Nhóm **Tiêm lỗi · chỉ mô phỏng** hỗ trợ phát lại trigger, dừng heartbeat và ngắt kết nối để xem cách trạm xử lý sự cố. Các tín hiệu này phục vụ chất lượng sản phẩm. An toàn máy dùng hệ thống an toàn độc lập. [Bảng thanh ghi và bắt tay](PLC_INTERFACE.md)

![Trang PLC với thanh ghi, trạng thái bắt tay và công cụ tiêm lỗi mô phỏng](../assets/screenshots/09_plc_vi.png)

## Nhật ký hệ thống

Dùng **Sự kiện hệ thống** để tìm lỗi theo mức độ hoặc thành phần. Mở **Nhật ký thay đổi** để xem thao tác lưu công thức, cài đặt hoặc xét duyệt. **Tệp nhật ký** hiển thị phần cuối của tệp nếu ứng dụng đã tạo tệp log. Khi điều tra một lượt `REVIEW`, đối chiếu thời gian, mã lỗi và sê-ri với **Lịch sử**.

![Trang Nhật ký hệ thống với danh sách sự kiện và thông báo](../assets/screenshots/10_logs_vi.png)

## Cài đặt

Kiểm tra ngôn ngữ, giao diện, nhận dạng dây chuyền/trạm, ca làm việc và chính sách giữ ảnh. Múi giờ nhà máy ảnh hưởng cách đọc khoảng ngày và ca. Giữ chế độ PLC mô phỏng khi chạy demo. Sau khi lưu, ngôn ngữ và giao diện áp dụng ngay. Khởi động lại để áp dụng các thiết lập còn lại.

![Trang Cài đặt với ngôn ngữ, chính sách ảnh, camera, PLC và ca làm việc](../assets/screenshots/11_settings_vi.png)
