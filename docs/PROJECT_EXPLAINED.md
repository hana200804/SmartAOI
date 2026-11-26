# SmartAOI từ ảnh đầu vào đến quyết định chất lượng

Tài liệu này dùng để tập trình bày SmartAOI trước người phỏng vấn kỹ thuật. Mô tả đây là **nguyên mẫu AOI cho portfolio**. PLC, băng tải và nguồn ảnh trong demo đều mô phỏng. Khi nói về SMT, dùng bối cảnh các nhà máy điện tử nói chung. Phân biệt bài đo trên dữ liệu công khai, thử nghiệm tổng hợp và kết quả tích hợp.

## Bài toán trong dây chuyền SMT

Sau in kem hàn, SPI (*solder paste inspection*) kiểm tra lượng kem trên pad, chẳng hạn vị trí, chiều cao hoặc thể tích. Máy gắp đặt (*pick-and-place*) lắp linh kiện, lò reflow tạo mối hàn, rồi AOI sau reflow kiểm tra những đặc điểm nhìn thấy như thiếu linh kiện, lệch, cực tính, dựng đứng hoặc cầu hàn lộ ra. ICT (*in-circuit test*) và kiểm tra chức năng bổ sung bằng chứng điện. AXI (*automated X-ray inspection*) có thể kiểm tra mối hàn khuất dưới thân linh kiện. Vị trí và bước kiểm tra cụ thể phụ thuộc sản phẩm. [Luồng SMT và phân vai SPI/AOI/AXI, Melexis](https://media.melexis.com/-/media/files/documents/application-notes/handling-and-assembly/guidelines-surface-mount-technology-smt-soldering-application-note-melexis.pdf)

SmartAOI minh họa vấn đề trạm nhận đúng ảnh của đúng sản phẩm, tìm bất thường, quyết định hướng xử lý, trả trạng thái cho bộ điều khiển và lưu đủ bằng chứng để người vận hành xem lại. DeepPCB là ảnh PCB trần có ảnh mẫu đi cặp, hữu ích để thử đối chiếu đường mạch. VisA PCB là ảnh bo có linh kiện, hữu ích để thử phát hiện bất thường thị giác. Dữ liệu này chưa xác nhận khả năng đo mối hàn sau reflow hay nghiệm thu theo tiêu chuẩn sản phẩm. [Kiến trúc](ARCHITECTURE.md) · [Dữ liệu và giấy phép](DATASETS_AND_LICENSES.md)

## Theo dõi một sản phẩm từ đầu đến cuối

1. PLC mô phỏng đưa sản phẩm đến vị trí và đặt `PLC_TRIGGER` cùng `PART_ID`. Station theo dõi heartbeat, kiểm tra trạng thái và đánh dấu `BUSY` khi nhận lượt.
2. `LineRunner` lấy `Frame` từ nguồn camera với hạn chờ. Context đi kèm mã sản phẩm, FOV, serial nếu có, ca, line, trạm và cờ `simulated`. `part_id` phục vụ giao thức PLC, FOV chọn ảnh mẫu, serial phục vụ truy xuất. Nếu camera lỗi, service nhận một job acquisition error để tạo kết quả có lý do.
3. `InspectionService` đưa job vào hàng đợi giới hạn. Worker lấy pipeline đã gắn recipe, kiểm tra ảnh và chạy các inspector đã bật. Các inspector giao tiếp bằng `InspectorOutput` gồm trạng thái, lỗi, phát hiện, điểm hoặc bản đồ và metadata. Những adapter cần căn ảnh xử lý tại module của mình. Hộp hiển thị trả về tọa độ ảnh vào.
4. Pipeline chọn serial đã có trong context trước, sau đó mới dùng serial từ OCR nếu có. `DecisionEngine` đọc các output và ngưỡng recipe, cho `PASS`, `FAIL` hoặc `REVIEW` kèm lý do. Pipeline lưu ảnh và kết quả theo chính sách. Lỗi lưu có thể hạ `PASS` xuống `REVIEW`, còn kết quả `FAIL` vẫn giữ hướng loại.
5. Station gửi kết quả, mã lỗi, thời gian và ID xác nhận qua Modbus TCP. PLC đối chiếu ID, nhận kết quả và gửi ACK. HMI nhận cập nhật qua Qt bridge để hiển thị ảnh, trạng thái, hàng đợi và lịch sử. GUI dùng chung backend với CLI và dòng mô phỏng.

[LineRunner](../app/services/line_runner.py) · [InspectionService](../app/services/inspection_service.py) · [Pipeline](../core/inspection_pipeline.py) · [Mô hình dữ liệu](../core/models.py)

### Ranh giới phần mềm

`core` xác định hợp đồng và chính sách quyết định. Adapter camera, PLC, DB và mô hình thực hiện các tác vụ cụ thể. `AppContext` ghép config, recipe, factory, service và repository. Recipe là cấu hình có phiên bản cho một kiểu sản phẩm, gồm kích thước ảnh, ROI, phương pháp căn chỉnh, inspector cần chạy và luật xử lý. Factory biểu diễn việc thiếu model như inspector lỗi để cấu hình cần model vẫn đi qua chính sách fail-safe. `QtBridge` chuyển tín hiệu sang luồng GUI. UI có kiểm tra trực tiếp, hàng loạt, lịch sử, phân tích, recipe, model, camera, PLC và nhật ký.

[AppContext](../app/services/app_context.py) · [Inspector factory](../app/services/inspector_factory.py) · [Recipe](../core/recipe.py) · [Qt bridge](../app/gui/bridge.py) · [Kiểm thử HMI](../tests/test_gui_ops.py)

## Các module và cách bảo vệ thiết kế

| Module | Vì sao dùng và tham số cần nói rõ | Lỗi thường gặp và bằng chứng kiểm tra |
| --- | --- | --- |
| Camera và acquisition | `CameraSource` tách file, thư mục, video và nguồn mô phỏng. `FrameGrabber` hỗ trợ preview có hàng đợi giới hạn. Line lấy ảnh theo lượt trigger với timeout và giữ metadata ảnh. Adapter GenICam là điểm mở rộng. | File hỏng, EOF, timeout và kết nối mất đi theo đường lỗi. Không lẫn preview với ảnh đã gắn ID. Kiểm thử adapter, grabber, camera fault toàn line và che thông tin xác thực URI. [Camera](CAMERA.md) · [Kiểm thử tích hợp](../tests/test_integration_line.py) |
| Golden và căn chỉnh | Chọn mẫu theo FOV. ORB/AKAZE ghép đặc trưng Hamming qua Lowe ratio, RANSAC ước lượng homography và ECC có thể tinh chỉnh. Fallback thử template matching rồi phase correlation khởi tạo ECC. Kiểm tra inlier, reprojection, phép biến đổi, tương quan và độ phủ. | Nền lặp, thiếu texture, ảnh mờ hoặc biến dạng cục bộ làm phép căn chỉnh sai hoặc bị từ chối. Kiểm thử phép biến đổi đã biết, ảnh nhiễu không liên quan, fallback và chiếu hộp về ảnh gốc. [Căn chỉnh](../vision/alignment/registration.py) · [Kiểm thử](../tests/test_alignment.py) |
| So mẫu theo ROI | Làm mờ ảnh xám, tính SSIM cục bộ và chênh lệch vượt biên cực tiểu/cực đại ảnh mẫu. Dùng `edge_tolerance_px`, `diff_threshold`, `ssim_threshold`, kích thước kernel và diện tích tối thiểu để kiểm soát vùng sai khác. Mở/đóng hình thái rồi tách contour theo cực tính. | Dung sai quá rộng có thể xóa lỗi nhỏ sát cạnh. Thay đổi sáng tối có thể đảo ý nghĩa vật liệu. Các test kiểm tra ảnh giống, lỗi nhỏ trái cực tính, ROI bị tắt và rìa không phủ sau warp. [Golden inspector](../vision/golden/inspector.py) · [Kiểm thử](../tests/test_golden.py) |
| PatchCore | Backbone tiền huấn luyện trích đặc trưng patch. Fit trên ảnh normal, lấy reservoir ứng viên rồi chọn coreset đại diện. Suy luận bằng khoảng cách đến patch normal gần nhất. Điều chỉnh backbone, kích thước ảnh, `candidate_limit`, cỡ bank và `k`. | Bank nhỏ bỏ sót kiểu normal hiếm. Bank lớn tăng bộ nhớ và chi phí tìm kiếm. Điều kiện ánh sáng mới vẫn có thể làm điểm tăng. Kiểm thử reservoir, artifact và ảnh tổng hợp, kèm ablation trên VisA. [Mã PatchCore](../vision/anomaly/patchcore.py) · [Kiểm thử](../tests/test_anomaly.py) |
| PaDiM | Ước lượng trung bình và hiệp phương sai của đặc trưng normal tại từng vị trí. Suy luận bằng khoảng cách Mahalanobis. Chọn số kênh và regularization để ổn định hiệp phương sai. | Mẫu normal lệch pose hoặc vị trí linh kiện làm phân bố theo vị trí kém đại diện. Kiểm thử localization tổng hợp và chấm cùng split VisA với PatchCore. [Mã PaDiM](../vision/anomaly/padim.py) · [Báo cáo](reports/ANOMALY_EVAL.md) |
| YOLO và ONNX | Detector có giám sát học hộp và lớp lỗi. Letterbox giữ tỷ lệ, NMS theo lớp loại hộp chồng, và hậu xử lý chiếu tọa độ về ảnh gốc. Tiling có thể giữ chi tiết lỗi nhỏ, đổi lại phải ghép hộp giữa tile và trả thêm chi phí xử lý. | Nhãn thiếu, crop cùng nhóm xuất hiện xuyên tập và thiếu bo tốt làm sai kỳ vọng. Kiểm thử hình học, ghép tile, inspector lỗi khi thiếu model. Báo cáo hiện tại dùng checkpoint smoke, có chấm riêng trên mẫu tốt. [Huấn luyện](TRAINING.md) · [Kiểm thử](../tests/test_detection.py) |
| QR, barcode và OCR | OpenCV đọc mã, RapidOCR đọc chữ. ROI nhãn giảm nhiễu. Sau chuẩn hóa, regex kiểm tra serial. Mã hợp lệ được ưu tiên và các serial xung đột trong cùng nguồn được đưa về trạng thái không xác định. | Mờ, mất tương phản, sai định dạng, nhiều nhãn. Engine lỗi khác với đọc xong mà không có serial. Khi cần serial, thiếu serial đưa bo sang review nếu chưa có điều kiện fail. Đã thử bằng nhãn tổng hợp. [OCR](OCR.md) · [Kiểm thử](../tests/test_ocr.py) |
| Lưu trữ, HMI và báo cáo | SQLite/SQLAlchemy lưu lượt, hộp lỗi, phiên bản model/recipe, lý do, ảnh và sự kiện. GUI đọc dữ liệu, lọc lịch sử, xem xu hướng/Pareto, ghi xét duyệt riêng và xuất báo cáo. | Lỗi lưu hoặc số không hữu hạn có thể làm mất khả năng truy xuất. Kiểm thử transaction, roundtrip, số không hữu hạn và xuất file. [Cơ sở dữ liệu](DATABASE.md) · [Kiểm thử](../tests/test_database.py) |

## Decision Engine và fail-safe

Fail-safe ở đây là chính sách **chất lượng và truy xuất**. Đầu ra có lỗi hoặc số không hữu hạn được xét trước quy tắc lỗi sản phẩm. Điểm anomaly âm, `NaN` hoặc vô cực, và confidence ngoài miền hợp lệ đều vào nhánh `INVALID_SCORE`. Nếu lỗi hệ thống có mặt, recipe chỉ cho chọn `REVIEW` hay `FAIL`. Inspector bắt buộc bị thiếu đi qua chính sách riêng. Tiếp theo, điểm dưới ngưỡng giữ có thể bị bỏ qua, điểm nghi ngờ thành `REVIEW`, còn phát hiện xác nhận được xét theo ROI hoặc loại lỗi nghiêm trọng, diện tích, số lượng và override. Anomaly có ngưỡng review và fail riêng. Trong các quy tắc chất lượng, `FAIL` ưu tiên hơn `REVIEW`. `PASS` là kết quả khi mọi kiểm tra bắt buộc hợp lệ và không có điều kiện giữ hay loại.

`REVIEW` hướng sản phẩm tới xác minh theo quy trình tích hợp. Kết quả review của người vận hành được lưu riêng khỏi phán quyết gốc, vì cần giữ bằng chứng và lịch sử. Liên động E-stop, rèm quang và bảo vệ cơ khí thuộc thiết bị an toàn độc lập được thẩm định. Bộ quyết định bằng ảnh không thực hiện chức năng bảo vệ con người. [Luật quyết định](../core/decision_engine.py) · [Hợp đồng PLC](PLC_INTERFACE.md) · [Kiểm thử quyết định](../tests/test_decision_engine.py)

## Handshake, lỗi mạng và dừng line

`PART_ID` và `ACK_PART_ID` được tách thành word thấp/cao. Vision công bố `RESULT`, `ERROR_CODE` và thông tin lượt trước khi báo `COMPLETE`. PLC chỉ nhận kết quả khớp ID, hạ trigger và gửi `RESULT_ACK`. Vision xoá trạng thái hoàn tất để trở về `READY`. Heartbeat phát riêng trong lúc callback xử lý ảnh để phân biệt mất liên lạc với một lượt đang chạy. Bên PLC mô phỏng có deadline và đi hướng reject nếu lượt hết hạn. Vision kiểm tra lại ID, trigger và phiên kết nối trước khi trả kết quả đến muộn.

Dedupe dùng để phát lại kết quả cho xung lặp cùng lượt trong phiên liên tục. Session epoch giúp cô lập cache và kết quả đang xử lý từ phiên cũ. PLC thật vẫn cần hợp đồng ID rõ ràng và cách nhận biết khởi động lại. `stop()` khoá việc nhận lượt mới rồi chờ bộ đếm in-flight về rỗng trong hạn, trước khi đóng tài nguyên. Timeout dừng được ghi lỗi. Một lần chờ hết hạn ở caller cũng không đồng nghĩa code inference đã dừng.

[Bảng thanh ghi và sơ đồ trình tự](PLC_INTERFACE.md) · [StationController](../industrial/plc/station.py) · [Kiểm thử PLC và station](../tests/test_station.py)

## Mô hình dữ liệu và cách đọc KPI

- **Inspection** chứa ID lượt, product/serial, ca, thời điểm, trạng thái gốc, lý do, thời gian, đường dẫn ảnh, recipe/hash và metadata model. **DefectRecord** chứa nguồn phát hiện, loại, hộp, confidence và metadata liên kết với lượt. **AuditEntry**, **SystemEvent** và **OperatorReview** giữ thay đổi, sự cố và xét duyệt. Lọc cờ mô phỏng trước khi so sánh nhóm dữ liệu.
- **Pass rate** lấy số lượt `PASS` chia tổng lượt đã lọc. Một serial chạy lại có thể xuất hiện nhiều lượt. **FPY** lấy số serial khác rỗng có lượt đầu `PASS` chia số serial trong tập lọc. Repo tìm lượt đầu trong lịch sử theo timestamp và ID, với điều kiện cùng trạng thái mô phỏng nếu bộ lọc đặt cờ đó. Thiếu định danh đáng tin làm suy yếu FPY.
- **Defect rate** trong KPI đếm lượt có phát hiện xác nhận chia tổng lượt. **Pareto** đếm bản ghi lỗi theo loại, sắp giảm dần rồi tính phần trăm tích lũy. Một bo có thể đóng góp nhiều lỗi. Pareto giúp chọn loại cần điều tra, rồi dùng ảnh, vị trí và lot để kiểm tra nguyên nhân. **Throughput** đếm lượt trên khoảng thời gian đo. **P95 latency** mô tả phần đuôi của phân bố và cần được tính với phạm vi thời gian rõ ràng.

[Schema DB](../database/models.py) · [Công thức KPI](../database/kpi.py) · [Chính sách và export](DATABASE.md)

## Đọc kết quả đánh giá như kỹ sư

### Chia tập, hiệu chỉnh và chống rò rỉ

- Fit tham số mô hình hoặc dựng golden bằng train. Dùng validation hoặc calibration để chọn ngưỡng và các quyết định thiết kế. Khóa cấu hình trước khi chấm test. Mọi lần chọn theo test, gồm F1-max và việc chọn artifact VisA có AUROC test cao nhất, cần được nói rõ và xác nhận trên tập độc lập.
- Với DeepPCB, crop cùng nhóm có thể mang bố cục và kết cấu gần nhau. Giao thức chính thức cho phép so sánh các kết quả công khai. Kiểm toán dHash và giao thức group holdout giúp xác định nguy cơ học thuộc theo nhóm. Việc kiểm toán đã thực hiện, còn checkpoint YOLO đo trong hồ sơ là smoke trên split chính thức. [Audit JSON `protocols`](../evaluation/reports/deeppcb_data_audit.json) · [Báo cáo YOLO](reports/DETECTION_EVAL.md)
- Với VisA, giữ lại ảnh normal từ official train để hiệu chỉnh ngưỡng, còn test gồm cả normal và anomaly. Chọn theo độ ổn định trên normal giúp đặt mức báo nhầm thực nghiệm. Hiệu quả bắt lỗi và FRR ngoài mẫu phải đọc trên test. Golden Sample dùng trung vị ảnh normal đã căn. PatchCore và PaDiM fit đặc trưng normal.

### Chỉ số trả lời câu hỏi nào

| Chỉ số | Cách đọc |
| --- | --- |
| Precision, recall và F1 | Precision là phần dự đoán có ghép đúng. Recall là phần nhãn được tìm thấy. F1 là trung bình điều hòa. Ghi rõ đơn vị ảnh, bo hay hộp và quy tắc ghép trước khi so. |
| IoU, AP, mAP | IoU là giao chia hợp của hai hộp. AP tổng hợp đường precision–recall của một lớp qua các mức confidence với quy tắc IoU đã chọn. mAP lấy trung bình qua lớp và, tùy định nghĩa, qua các ngưỡng IoU. NMS IoU dùng lúc hậu xử lý, còn matching IoU dùng lúc chấm. |
| Image AUROC và pixel AUROC | AUROC đo khả năng xếp ưu tiên mẫu lỗi so với mẫu tốt trên các ngưỡng. Mức ảnh và mức pixel có hai mẫu số khác nhau. Nền lớn và việc loại ảnh căn thất bại ảnh hưởng phép so pixel. |
| F1-max và điểm vận hành | F1-max quét ngưỡng trên dữ liệu có nhãn, mô tả khả năng tốt nhất trong phép đo đó. Recall và FRR tại ngưỡng đã khóa mới cho thấy trade-off ở điểm vận hành cụ thể. |
| FRR và escape | FRR là phần hàng tốt bị đánh dấu hoặc giữ lại theo quy tắc công bố. Escape là hàng lỗi lọt qua. Phải nói rõ `REVIEW` được tính ra sao và đơn vị là bo, crop, ảnh hay lỗi. |
| Mean và P95 | Mean tóm tắt độ trễ bình quân. P95 cho biết ngưỡng mà phần lớn lượt không vượt. Ghi backend, input, phần đo, warmup và phạm vi trước khi suy ra line takt. |

### Kết quả có thể bảo vệ

| Phép đo | Kết quả và điều kiện | Nguồn tái hiện |
| --- | --- | --- |
| Golden DeepPCB | Với `orb` trên official test, F1 hộp sát là **6,205%**, F1 hộp giãn theo quy ước nhãn **92,797%**, tỷ lệ nhãn chứa tâm **93,503%**. Giãn hộp chỉ áp dụng khi chấm. Loại nhầm trên ảnh tốt biến đổi tổng hợp là **3/100**. | `.venv/bin/python -m evaluation.golden_eval_deeppcb`. [JSON `test.orb`, `synthetic_good_false_rejects`](../evaluation/reports/golden_deeppcb.json) |
| Golden trên VisA | AUROC mức ảnh macro **0,8400** ở PCB1–PCB4. PCB2 đạt **0,9342** và recall **75%** tại ngưỡng hiệu chỉnh normal với FRR test **6%**. So sánh công bố trong báo cáo Golden dùng lượt W4 ban đầu. | `.venv/bin/python -m evaluation.golden_eval_visa`. [JSON `macro`, `results[class=pcb2]`](../evaluation/reports/golden_visa.json) · [Báo cáo](reports/CLASSICAL_VS_DL.md) |
| PatchCore mở rộng trên VisA | Wide ResNet-50-2 trên PCB1 đạt AUROC ảnh **0,9416**, recall **87%** và FRR test **15%** tại ngưỡng normal. Ba chỉ số trả lời ba câu hỏi khác nhau. | `.venv/bin/python -m evaluation.anomaly_eval_visa`, với đường dẫn đích ghi trong trường `command`. [JSON `results[class=pcb1,method=patchcore,backbone=wide_resnet50_2]`](../evaluation/reports/anomaly_visa.json) |
| YOLO DeepPCB (120 epoch, Kaggle T4) | YOLO11n `official`: mAP@50 **0,9674** với ONNX CPU. Ở ngưỡng 0,25 loại oan **30,0%** mẫu tốt; ở ngưỡng 0,80 chọn trên validation còn **4,0%**, 2/500 ảnh lỗi bị lọt, recall hộp **0,7666**. | [Lệnh trong báo cáo](reports/DETECTION_EVAL.md) · [JSON đánh giá](../evaluation/reports/detection_deeppcb_yolo11n_official.json) · [JSON quét ngưỡng](../evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json) |
| OCR tổng hợp | Exact match cho chữ OCR **89,56%**, đo trên nhãn tổng hợp sau chuẩn hóa. | `.venv/bin/python -m evaluation.ocr_eval_synthetic --labels 200 --seed 2026 --output evaluation/reports/ocr_synthetic.json`. [JSON `simulated`, `overall.ocr`](../evaluation/reports/ocr_synthetic.json) |

## Những lỗi đã tìm ra trong review

| Ca | Gốc vấn đề, cách sửa và bài học |
| --- | --- |
| DeepPCB và hộp nhãn chừa lề | Blob thật hẹp nên tâm có thể đúng nhưng IoU với nhãn rộng vẫn thấp. Ảnh đã căn sẵn vẫn có sai lệch mép đường mạch. Thêm dải dung sai cực tiểu/cực đại để giảm nhiễu biên, giữ hộp thật trong inspector và công bố riêng hộp giãn, hộp sát, tỷ lệ trúng tâm. Bài học là kiểm tra hình trực quan và hợp đồng nhãn trước khi tối ưu chỉ số. [Báo cáo và ví dụ](reports/GOLDEN_EVAL.md) |
| `NaN` lọt thành `PASS` | So sánh ngưỡng với `NaN` trả false, nên đường lệnh cũ có thể rơi xuống `PASS`. Kiểm tra tính hữu hạn trước quyết định. Phép ghi DB biểu diễn số không hữu hạn bằng NULL và giữ dấu vết trong JSON để ca review vẫn truy xuất được. [Quyết định](../core/decision_engine.py) · [Kiểm thử DB](../tests/test_database.py) |
| PLC phát lại `PASS` cũ | PLC restart có thể dùng lại ID. Cache key chỉ dựa trên ID có thể trả kết quả của bo trước cho bo chưa kiểm tra. Ràng buộc cache theo session epoch và bỏ kết quả từ phiên cũ. Kiểm thử reconnect, mất heartbeat và ID dùng lại. [Kiểm thử station](../tests/test_station.py) · [Giao tiếp PLC](PLC_INTERFACE.md) |
| Bank PatchCore quá nhỏ | Số ứng viên và cỡ bank cùng đổi dễ làm kết luận sai. Ablation giữ cỡ bank rồi đổi reservoir, sau đó giữ reservoir lớn và đổi bank. Trên các cặp PCB/backbone trong ablation, AUROC ảnh trung bình lần lượt **0,8580 → 0,8736 → 0,9225**. Cỡ bank lớn tăng độ phủ kiểu normal và thêm chi phí artifact/tìm kiếm. [Lệnh và bảng ablation](reports/ANOMALY_EVAL.md) · [JSON `ablation_settings`, `results[].image_auroc`](../evaluation/reports/anomaly_visa_ablation.json) |
| Race khi dừng line | `stop()` từng có thể trả về trong lúc lượt đang chạy còn ghi DB. Chặn lượt mới vào, dùng `Condition` và bộ đếm in-flight, giảm bộ đếm trong `finally` và chờ có deadline. Test dựng một lượt chậm để xác nhận thứ tự dừng và ghi. [Mã dừng line](../app/services/line_runner.py) · [`test_stop_waits_for_in_flight_unit`](../tests/test_integration_line.py) |

## Nếu đưa sang nhà máy điện tử

1. Chốt đặc tính cần đo với chất lượng và kỹ sư quy trình, gồm revision bo, loại lỗi, vùng quan sát, chuẩn chấp nhận theo sản phẩm, mức sai lệch đo cho phép và cách xác nhận nhãn. Thử camera, lens, chiếu sáng, đồ gá, trigger và fiducial trước khi điều chỉnh model.
2. Lấy mẫu qua lot, ca, revision, nhà cung ứng và thay đổi thiết bị. Dùng bo xác nhận và lỗi có thật với xác minh độc lập. Chia theo nguồn sinh ảnh hoặc theo thời gian, giữ riêng tập nghiệm thu. Đo repeatability, reproducibility, false call và escape ở ngưỡng vận hành.
3. Chạy song song khi chưa dùng kết quả để phân loại. Ghi lỗi ảnh/model/PLC riêng khỏi lỗi thiết kế bo. Đo độ trễ từ sensor đến cơ cấu phân loại, bao gồm chờ hàng đợi, lưu trữ, thời gian xử lý đuôi và timeout. Tiêm lỗi mất ảnh, mất kết nối, restart hoặc trễ kết quả. Đánh giá giao thức điều khiển và mạch safety độc lập với phần mềm.
4. Khi đã nghiệm thu, kiểm soát recipe/model theo phiên bản, rollback, thay đổi mã bo và phân quyền review. Dùng KPI theo ca và Pareto để chọn phạm vi điều tra, rồi đối chiếu SPI, dữ liệu gắp đặt, profile reflow và kiểm tra xác minh. Đưa đo kích thước và lỗi mối hàn khuất vào các phép đo đủ điều kiện riêng.

## Cách trình bày trong 2 phút và 10 phút

**Bản 2 phút.** Nói mục tiêu của trạm AOI trước. Lần theo một bo từ trigger đến ảnh, verdict, ACK và lịch sử. Nêu đóng góp bản thân có thể chứng minh bằng mã hoặc phép đo. Chọn một kết quả và nói điều kiện của nó. Chốt bằng một lỗi đã sửa và tiêu chí cần đạt trước khi chạy thật.

**Bản 10 phút.** Mở bằng vị trí AOI so với SPI và ICT. Vẽ luồng dữ liệu và handshake, sau đó giải thích vì sao chọn Golden cho ảnh đi cặp, YOLO cho lỗi đã biết và PatchCore/PaDiM cho dữ liệu train normal. Chỉ vào bảng chỉ số, nêu riêng ngưỡng hiệu chỉnh và F1-max. Diễn giải hai ca review, một ca về phương pháp đo và một ca về tính đúng của hệ thống. Cuối cùng mở GUI, cho xem lỗi hệ thống chuyển review, ảnh/hộp và lịch sử, rồi nói cách thiết kế thử nghiệm tại trạm thật. [Kịch bản demo](DEMO_VIDEO_SCRIPT.md) · [Bộ câu hỏi luyện tập](INTERVIEW_QA.md)
