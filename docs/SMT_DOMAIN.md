# SmartAOI trong quy trình PCB và SMT

SmartAOI là nguyên mẫu kiểm tra ảnh. Bảng công đoạn dưới đây tóm tắt kiến thức ngành và đối chiếu với năng lực trong repo. Trình tự và độ bao phủ thay đổi theo sản phẩm, yêu cầu khách hàng và thiết kế dây chuyền.

## Từ PCB trần đến sản phẩm đóng gói

PCB trần mang đường dẫn, pad và lỗ kết nối. Quy trình chế tạo thường gồm tạo hình và khắc lớp đồng, ép lớp, khoan, mạ lỗ, phủ solder mask và hoàn thiện bề mặt. PCBA là PCB đã lắp linh kiện. Dây chuyền SMT in kem hàn lên pad, gắp đặt linh kiện rồi nung chảy kem hàn trong lò reflow. Có thể lặp chu trình theo từng mặt bo. [Quy trình chế tạo PCB, nhóm tác giả bộ dữ liệu](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263390/) · [Phối hợp SPI, mounter và AOI, Omron](https://www.omron.com/global/en/technology/omrontechnics/vol51/001.html)

| Công đoạn | Mục đích và lỗi thường gặp | Liên hệ SmartAOI |
|---|---|---|
| Chế tạo PCB trần | Kiểm tra đứt mạch, chập đồng, khuyết cạnh, gai đồng, lỗ kim hoặc đồng thừa. Kiểm tra điện xác nhận mạng kết nối theo thiết kế. | Golden và YOLO smoke được đánh giá trên ảnh bo trần DeepPCB. Chưa đo thông mạch hoặc trở kháng. |
| Máy in kem hàn và SPI | Máy in ép kem hàn qua stencil. SPI kiểm tra diện tích, vị trí, chiều cao hoặc thể tích kem hàn. Thiếu, thừa, lệch kem hoặc kem nối hai pad là dấu hiệu upstream. | Chưa tích hợp máy in, SPI hoặc phép đo thể tích. |
| Pick & place và AOI trước reflow | Máy gắp đặt đặt linh kiện theo chương trình. AOI kiểm tra linh kiện thiếu, lệch, xoay, sai loại hoặc đảo cực khi ảnh có đủ dấu hiệu nhận dạng. | Có pipeline ROI, ảnh mẫu và OCR cho vùng cấu hình. Chưa nhập BOM, tọa độ placement hoặc xác thực các lớp lỗi này trong môi trường SMT. |
| Reflow và AOI sau reflow | Kem hàn chảy khi được gia nhiệt để tạo mối nối. Các lỗi có thể thấy gồm cầu hàn, thiếu hoặc thừa hàn, dựng đầu linh kiện (tombstoning), chân nhấc, lệch và sai cực tính. | HMI và verdict mô phỏng vị trí trạm AOI. VisA dùng cho đánh giá bất thường trên bộ ảnh công khai. Chưa xác thực phát hiện lỗi mối hàn sau reflow. |
| AXI | Dùng tia X kiểm tra mối hàn khuất, như hốc rỗng (voids) và một số lỗi kết nối dưới BGA. | Chưa có nguồn ảnh tia X, thuật toán AXI hoặc phép đo độ rỗng. |
| ICT và FCT | ICT dùng fixture tiếp xúc test point để kiểm tra kết nối và đặc tính điện. FCT cấp nguồn, kích thích đầu vào rồi xác minh đầu ra hoặc giao tiếp chức năng. | Chưa tích hợp fixture, phép đo điện hoặc test chức năng. |
| FATP | Trong tài liệu này, FATP là lắp ráp cuối, kiểm tra thành phẩm và đóng gói. Có thể gồm nạp firmware, kiểm cơ khí, kiểm nhãn và đối chiếu serial. | Có OCR/mã và lịch sử tra serial. Chưa điều khiển lắp ráp, kiểm thử hoặc đóng gói. |

[DeepPCB, mô tả từ nhóm tác giả](https://github.com/tangsanli5201/DeepPCB) · [SPI, AOI và AXI, Omron](https://automation.omron.com/en/us/products/category/automated-inspection) · [ICT và FCT, Keysight](https://www.keysight.com/zz/en/use-cases/consolidating-ict-and-fct-test.html)

## Lập chương trình và đánh giá AOI

- **Quang học và đồng bộ.** Chọn cảm biến, trường nhìn, độ phân giải hữu dụng, độ sâu trường ảnh và góc chiếu cho lỗi cần thấy. Ring chiếu quanh trục, coaxial phù hợp với một số bề mặt phẳng phản xạ, dome khuếch tán ánh sáng quanh bề mặt bóng hoặc cong. Với băng tải, cân nhắc global shutter và đồng bộ trigger với cảm biến vị trí hoặc encoder. Đo nhòe và độ lặp lại ở tốc độ vận hành. SmartAOI có adapter camera và thử nguồn trên HMI, còn trigger phần cứng và hiệu chuẩn quang chưa qua nghiệm thu. [Quang học và chiếu sáng đồng trục, Edmund Optics](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/in-line-telecentric-illumination-for-machine-vision/) · [GenICam, EMVA](https://www.emva.org/standards-technology/genicam/introduction-new/)
- **Golden board và lập trình.** Chọn bo tốt đã được QA xác nhận, thu ảnh theo sản phẩm, revision, mặt bo và FOV dưới cấu hình quang cố định. Dùng fiducial để căn chỉnh và tạo ROI theo linh kiện hoặc đặc tính. Một golden duy nhất có thể làm nhầm biến thiên ngoại quan hợp lệ thành lỗi. SmartAOI có ảnh mẫu theo FOV, căn chỉnh và ROI trong recipe. Chưa có lập chương trình từ CAD/BOM. [Cặp ảnh mẫu và ảnh kiểm tra của DeepPCB](https://github.com/tangsanli5201/DeepPCB) · [Camera SmartAOI](CAMERA.md)
- **False call và escape.** False call là sản phẩm hoặc vị trí tốt bị gọi lỗi. Escape là lỗi thật đi qua cửa kiểm tra dưới verdict PASS. Chốt mẫu số theo bo hay vị trí và cách xử lý REVIEW, rồi đối chiếu với nhãn QA độc lập. Siết ngưỡng có thể giảm bỏ lọt nhưng tăng kiểm lại hoặc loại nhầm. SmartAOI có PASS, FAIL và REVIEW theo recipe. KPI trong DB cần ghép nhãn đối chứng trước khi suy ra tỷ lệ bỏ lọt. [Kế hoạch nghiệm thu](DEPLOYMENT.md)
- **IPC-A-610.** Tiêu chuẩn mô tả khả năng chấp nhận của cụm điện tử đã lắp. Ở mức khái niệm, Class 1 dùng cho sản phẩm phổ thông, Class 2 cho sản phẩm cần hoạt động ổn định và tuổi thọ dài hơn, Class 3 cho ứng dụng đòi hỏi độ tin cậy cao hoặc phải hoạt động khi được yêu cầu. Khách hàng và bên sản xuất cần thống nhất class, bản phát hành và các yêu cầu áp dụng. SmartAOI dùng quy tắc trong recipe và chưa có hồ sơ đánh giá theo IPC. [Phần giới thiệu công khai IPC-A-610E về cách phân lớp](https://www.ipc.org/TOC/IPC-A-610E.pdf) · [Phạm vi ấn bản IPC-A-610J](https://www.ipc.org/TOC/IPC-A-610J_TOC.pdf)

## Chất lượng, truy xuất và kết nối

| Khái niệm | Cách dùng trong nhà máy | SmartAOI |
|---|---|---|
| SPC | Theo dõi biến thiên theo thời gian và điều tra tín hiệu vượt giới hạn kiểm soát. Giới hạn kiểm soát thống kê và giới hạn chấp nhận sản phẩm phục vụ hai quyết định khác nhau. | Có xu thế và lọc lịch sử. Chưa có biểu đồ kiểm soát và quy tắc SPC đã xác thực. [NIST, kiểm soát quá trình](https://itl.nist.gov/div898/handbook/pmc/section1/pmc12.htm) |
| FPY và Pareto | FPY tính tỷ lệ đạt ngay lần qua đầu tiên trong công đoạn đã định. Pareto xếp nhóm lỗi theo tần suất để ưu tiên điều tra. | FPY lấy verdict lần đầu theo serial có dữ liệu. Có Pareto từ lỗi đã lưu. Cần xác nhận quy tắc serial, sửa và thử lại tại dây chuyền thật. [Thuật ngữ ASQ](https://asq.org/quality-resources/quality-glossary) · [KPI trong repo](DATABASE.md) |
| Traceability và MES | Nối serial hoặc panel với lệnh sản xuất, lô vật liệu, công đoạn, kết quả và lịch sử sửa. MES điều phối thực thi và tập hợp bản ghi nhiều trạm. | Lưu serial, trạm, ca, người vận hành, recipe, model, verdict và ảnh theo chính sách. Chưa có truy xuất lô vật tư, lệnh sản xuất hoặc MES. [ISA-95, OPC Foundation](https://opcfoundation.org/markets-collaboration/isa-95/) |
| PLC và Modbus TCP | PLC chạy logic máy. Modbus TCP trao đổi thanh ghi theo yêu cầu và phản hồi. Hai bên thống nhất địa chỉ, kiểu dữ liệu, thứ tự word, quyền ghi và timeout. | Station đã trao đổi trigger, verdict và ACK qua Modbus TCP với simulator. Phần này trao đổi tín hiệu chất lượng. [Đặc tả Modbus](https://www.modbus.org/docs/Modbus_Application_Protocol_V1_1b.pdf) · [Bảng thanh ghi của repo](PLC_INTERFACE.md) |
| OPC UA | Cung cấp mô hình dữ liệu và cơ chế đọc, ghi hoặc đăng ký sự kiện. Cần cấu hình chứng chỉ, quyền và chế độ bảo mật khi tích hợp. | Là lựa chọn thiết kế cho gateway kết nối MES. Chưa có endpoint OPC UA trong SmartAOI. [Giới thiệu OPC UA](https://opcfoundation.org/about/opc-technologies/opc-ua/) |

Xem [kế hoạch triển khai](DEPLOYMENT.md) và [giới hạn bằng chứng hiện có](LIMITATIONS.md).
