# Kế hoạch đưa SmartAOI vào trạm thử công nghiệp

SmartAOI hiện là nguyên mẫu. Kế hoạch dành cho kỹ sư tích hợp, QA, OT và vận hành. Mỗi bước từ replay sang điều khiển phân luồng cần bằng chứng nghiệm thu ở dây chuyền mục tiêu và phương án trở lại quy trình kiểm tra hiện hành.

## Thiết bị và hình ảnh

| Hạng mục | Công việc trước khi lắp |
|---|---|
| IPC và GPU | Đo từ trigger tới lúc PLC nhận kết quả ở tải mục tiêu. Thử CPU trước, chọn GPU nếu model hoặc chu kỳ cần. Kiểm tra driver, bộ nhớ, nhiệt, dung lượng lưu ảnh, nguồn và khôi phục sau mất điện. Chốt môi trường và model export trên IPC thực tế. |
| Camera | Chọn GigE Vision nếu thiết kế mạng và khoảng cách phù hợp, hoặc USB3 Vision khi bố trí gần IPC và đáp ứng băng thông. Đo mất frame. Dùng frame counter và timestamp để gắn ảnh với sản phẩm. Adapter GenICam của repo cần hiện thực acquisition bằng SDK hoặc GenTL producer, rồi thử với đúng camera. |
| Ống kính | Chọn ống kính thường nếu phối cảnh còn trong dung sai. Xem xét telecentric khi độ cao bo thay đổi mà phép đo cần độ phóng đại ổn định. Đo FOV, độ sâu trường ảnh và khả năng phân giải tại lỗi nhỏ nhất QA yêu cầu. |
| Chiếu sáng | Thử ring để chiếu quanh trục, coaxial trên vùng phẳng phản xạ, hoặc dome để giảm điểm lóe trên bề mặt cong. Kiểm tra chi tiết mối hàn, solder mask và dấu cực tính. Lưu phơi sáng, gain, vị trí đèn và cấu hình strobe. |
| Encoder và trigger | Dùng cảm biến hiện diện hoặc encoder để chốt vị trí. Đo độ trễ trigger, phơi sáng và chuyển ảnh. Xác minh quan hệ ảnh–panel ở tốc độ mục tiêu, khi bo rung và khi dây chuyền dừng rồi chạy lại. |

[EMVA, GenICam](https://www.emva.org/standards-technology/genicam/introduction-new/) · [Edmund Optics, coaxial và telecentric](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/in-line-telecentric-illumination-for-machine-vision/) · [Adapter và cấu hình camera](CAMERA.md)

## Bàn giao PLC và chạy thử có kiểm soát

- [ ] Đối chiếu [bản đồ thanh ghi](PLC_INTERFACE.md) với dự án PLC trên bàn thử. Xác nhận địa chỉ/offset, Unit ID, thứ tự word, quyền ghi, giá trị khởi tạo, ngữ nghĩa heartbeat và alarm. Gắn phiên bản bản đồ với chương trình PLC.
- [ ] Chốt vòng đời `PART_ID`, thời gian giữ trigger và `PLC_RESULT_ACK`, đối chiếu `ACK_PART_ID` và xóa COMPLETE. Thử timeout, xung lặp, mất mạng, khởi động lại, heartbeat đứng, sai ID, AUTO/MANUAL và kết quả đến muộn. Xác minh bo đi vào ngăn đúng theo verdict và lỗi.
- [ ] Cấu hình `plc.mode: real`, `plc.allow_real_device: true`, địa chỉ, port, Unit ID và timeout được duyệt. Tạo đường khởi động riêng của trạm và truyền adapter camera đã nghiệm thu vào `LineRunner`. Lệnh `app.cli demo` và nút demo HMI dùng ảnh dataset. Dùng cấu hình riêng cho demo và trạm thật, rồi xác minh cờ `simulated` từ nguồn ảnh đến DB.
- [ ] Tách an toàn máy sang safety PLC hoặc relay an toàn do người đủ thẩm quyền thiết kế và thẩm định. E-stop, che chắn, rèm quang và liên động phải hoạt động độc lập với IPC, mạng và model. PLC chất lượng nên giữ hoặc loại sản phẩm khi thiếu verdict hợp lệ.
- [ ] Chạy ở chế độ quan sát để QC hiện hành quyết định phân luồng. Khi đã đối chiếu kết quả với bo vật lý, thử phân luồng có giám sát với vùng đệm review. Chỉ kích hoạt tự động sau khi kiểm tra quy trình quay về chế độ thủ công.

[Đặc tả Modbus](https://www.modbus.org/docs/Modbus_Application_Protocol_V1_1b.pdf) · [NIST, bảo mật OT](https://csrc.nist.gov/pubs/sp/800/82/r3/final)

## Dữ liệu golden, nhãn và ngưỡng

1. **Thu ảnh theo điều kiện sản xuất.** Lấy mẫu bo đạt từ nhiều lô, ca, lần đổi mã và vùng trường nhìn. Lưu ảnh gốc, serial/panel, mặt bo, FOV, lô, cấu hình quang và kết quả trạm đối chứng. Thu bo bị chặn, lỗi biên và lỗi hiếm. Dùng mẫu gây lỗi có kiểm soát khi QA phê duyệt trên trạm thử.
2. **Tạo nhãn độc lập.** QA lập danh mục lỗi theo sản phẩm và revision. Ghi lỗi ở mức bo và ROI, đánh dấu thiếu bằng chứng, thẩm định lại khi nhãn khác nhau. Dùng phép đo, ảnh phóng đại, AXI, ICT hoặc FCT theo loại lỗi. Golden cần truy xuất được người phê duyệt và điều kiện thu.
3. **Tách mẫu theo đơn vị sản xuất.** Chia train, calibration và nghiệm thu theo panel, lô hoặc thời điểm. Ảnh gần trùng của cùng bo nằm chung nhóm. Tách bộ thách thức có lỗi hiếm với mẫu đại diện phân bố tự nhiên.
4. **Hiệu chỉnh trên dữ liệu dây chuyền.** Cố định artifact. Chọn ngưỡng theo loại lỗi và dải REVIEW trên tập calibration, kiểm tra ảnh lệch và tải review. Khóa recipe trước khi chạy tập nghiệm thu giữ riêng. Báo theo mã bo, ca, linh kiện và nguồn cung để thấy trường hợp chất lượng suy giảm.

## MSA và tiêu chí nghiệm thu

Với phép đo liên tục như vị trí tương đối, dùng Gage R&R để tách độ lặp lại và độ tái lập. Chụp lại cùng bo và thay đổi người vận hành, gá, ca hoặc trạm theo thiết kế thí nghiệm. Ngẫu nhiên hóa thứ tự, có mẫu sát ngưỡng và kiểm tra độ lệch, độ ổn định theo thời gian. Với verdict phân loại, dùng phân tích đồng thuận thuộc tính và ma trận nhầm lẫn ở mức bo so với QA độc lập. [NIST, Gauge R&R](https://www.itl.nist.gov/div898/handbook/mpc/section4/mpc4.htm)

| Chỉ tiêu | Cách đo và điều kiện số do QA chốt trước thử |
|---|---|
| Escape rate | Số bo lỗi nhận PASS chia số bo lỗi đối chứng. Đặt mục tiêu tối đa theo loại lỗi và độ nghiêm trọng. Chốt cỡ mẫu, mức tin cậy và yêu cầu cận trên của khoảng tin cậy đạt mục tiêu. Báo cỡ mẫu kể cả khi chưa quan sát escape. |
| False call rate | Số bo tốt bị gọi lỗi chia số bo tốt đối chứng. Chốt dùng FAIL hay cả FAIL và REVIEW khi tính chi phí vận hành. Đặt mức tối đa theo khả năng kiểm lại và báo riêng lượng REVIEW. |
| Đồng thuận và độ lặp lại | Chốt tỷ lệ đồng thuận tối thiểu theo nhóm lỗi và điều kiện chụp. Mọi thay đổi ngưỡng sau phép thử cần một tập nghiệm thu chưa dùng. |
| Chu kỳ, fail-safe và truy xuất | Chốt giới hạn trigger–ACK theo takt time và đo ở tải mục tiêu. Thử mất điện/mạng, lỗi camera, DB và hết dung lượng. Đối chiếu serial, ảnh, kết quả, ngăn vật lý và đường xử lý REVIEW hoặc thiếu kết quả. |

Mục tiêu định lượng cần QA và chủ dây chuyền phê duyệt theo sản phẩm. [Bằng chứng và giới hạn của nguyên mẫu](LIMITATIONS.md)

## MES, lưu giữ và bàn giao vận hành

- **MES và OPC UA.** Định nghĩa hợp đồng với mã trạm, serial/panel, `inspection_id`, UTC, lệnh sản xuất, verdict gốc, quyết định review, recipe/model và mã lỗi. Dùng ID kiểm tra để chống ghi trùng khi retry. Nếu dùng OPC UA, thiết kế gateway với mô hình dữ liệu, quyền tối thiểu, danh sách tin cậy chứng chỉ và đối soát sau mất kết nối. Bổ sung hàng đợi bền vững trước khi phụ thuộc vào MES. [OPC UA](https://opcfoundation.org/about/opc-technologies/opc-ua/) · [ISA-95](https://opcfoundation.org/markets-collaboration/isa-95/)
- **PostgreSQL.** Chuẩn bị Psycopg và DB staging. Cấp tài khoản ứng dụng riêng, quản lý thông tin kết nối qua secret của môi trường và đặt `SMARTAOI_DB_URL`. Dùng TLS theo cấu hình OT. Thử tạo lược đồ, nhập theo thứ tự khóa ngoại, đối chiếu bản ghi/serial và thử ghi song song. SQLite đã chạy trong thử nghiệm local; runtime PostgreSQL cần kiểm tra với máy chủ DB. [Cấu hình và chuyển dữ liệu](DATABASE.md)
- **Thay đổi và rollback.** Phiên bản hóa recipe, golden, model, phần mềm và ánh xạ PLC. Ghi người phê duyệt và lý do trong audit log. Xác minh lượt đầu sau đổi mã và giữ bộ đã nghiệm thu để quay về khi có alarm hoặc drift.
- **Sao lưu và retention.** Chốt thời hạn lưu theo khách hàng và quyền truy xuất. Sao lưu nhất quán DB, thư mục ảnh, cấu hình, golden và model khỏi IPC. Phục hồi thử trên staging và kiểm tra đường dẫn ảnh. PostgreSQL có thể dùng dump hoặc sao lưu vật lý kèm WAL theo mục tiêu phục hồi. Đặt lịch dọn dữ liệu, cảnh báo dung lượng và giữ bản ghi đang điều tra. [Hướng dẫn sao lưu PostgreSQL](https://www.postgresql.org/docs/current/backup.html)
- **An ninh OT.** Phân vùng camera/PLC, IPC và IT/MES bằng switch/firewall quản lý được. Giới hạn bên đọc/ghi Modbus và tránh phơi cổng ra Internet. Dùng tài khoản riêng theo vai trò, giới hạn dịch vụ và truy cập từ xa, theo dõi bản vá và chứng chỉ trong lịch bảo trì. Gỡ bí mật khỏi log, bảo vệ tệp cấu hình camera và bản sao lưu bằng quyền phù hợp. [NIST, bảo mật OT](https://csrc.nist.gov/pubs/sp/800/82/r3/final)
