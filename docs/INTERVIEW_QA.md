# Luyện phỏng vấn kỹ thuật với SmartAOI

Dùng câu trả lời như dàn ý. Khi nói “em làm”, thay bằng đúng phần mình trực tiếp triển khai, đo, review hoặc tích hợp. Chủ động phân biệt dữ liệu công khai, ảnh tổng hợp và dây chuyền mô phỏng. [Tài liệu giải thích toàn hệ thống](PROJECT_EXPLAINED.md)

## CV/ML và phương pháp đánh giá

### 01. Computer vision giải quyết vấn đề gì ở trạm?

Camera tạo bằng chứng hình ảnh. Inspector biến ảnh thành vùng nghi lỗi hoặc điểm bất thường. Chính sách của sản phẩm biến bằng chứng thành hướng xử lý. Em lần theo cả ID, ảnh, thời điểm và quyết định để chứng minh kết quả thuộc đúng bo. [Pipeline](../core/inspection_pipeline.py)

### 02. Phân biệt classification, detection và segmentation?

Classification cho nhãn ở mức ảnh. Detection định vị bằng hộp, thường có lớp và confidence. Segmentation định vị theo pixel. Trong SmartAOI, YOLO trả hộp/lớp, còn anomaly trả điểm ảnh và bản đồ rồi có thể suy ra các hộp vùng nghi lỗi. [Detector](../vision/detection/inspector.py) · [Anomaly](../vision/anomaly/inspector.py)

### 03. Khi nào dùng precision hay recall?

Precision hỏi trong các ca báo lỗi, bao nhiêu ca ghép đúng. Recall hỏi trong các lỗi thật, bao nhiêu lỗi được tìm thấy. Ở AOI, chi phí review và nguy cơ escape khác nhau theo loại lỗi. Em đọc precision–recall ở mức bo và mức lỗi trước khi đề xuất ngưỡng. [Báo cáo detector](reports/DETECTION_EVAL.md)

### 04. AUROC cao cho phép tự động loại bo chưa?

AUROC mô tả ranking qua nhiều ngưỡng. Ví dụ PatchCore WRN trên VisA PCB1 có AUROC ảnh **0,9416**, recall **87%** và FRR **15%** tại ngưỡng hiệu chỉnh normal. Cần chốt ngưỡng trên tập calibration và xác nhận đạt mục tiêu ở tập độc lập. Lượt đánh giá dùng `.venv/bin/python -m evaluation.anomaly_eval_visa` với các tham số đích được lưu trong `command`. [JSON `results[class=pcb1,method=patchcore,backbone=wide_resnet50_2].{image_auroc,normal_calibration}`](../evaluation/reports/anomaly_visa.json)

### 05. F1-max khác F1 ở operating point thế nào?

F1-max chọn ngưỡng làm F1 cao nhất trên tập đang chấm. Nếu dùng nhãn test để tìm ngưỡng, đây là số mô tả lạc quan. F1 tại operating point dùng một ngưỡng đã khóa và trả lời chính sách đang vận hành tốt đến đâu. [Phép chọn ngưỡng](../vision/anomaly/calibration.py)

### 06. Làm gì để tránh data leakage?

Chia theo bo, nhóm ảnh nguồn, lot hoặc thời gian khi các crop gần nhau. Dùng validation để chọn tham số rồi khóa trước test. Audit DeepPCB dùng group overlap và dHash để tìm cặp gần giống. Group holdout được chuẩn bị sau khi kiểm toán, còn checkpoint đang báo cáo dùng split official. [Audit `protocols`](../evaluation/reports/deeppcb_data_audit.json) · [Cách chia tập](reports/DETECTION_EVAL.md)

### 07. Hiệu chỉnh bằng normal có đảm bảo FRR test không?

Ngưỡng phân vị từ normal giữ lại chỉ đặt mức báo nhầm trên mẫu hiệu chỉnh. Khi chiếu sáng, ca hoặc lô linh kiện đổi, điểm normal có thể dịch và phát sinh thêm báo nhầm. Em đo lại theo sản phẩm và lot, đồng thời mang nhãn lỗi độc lập để thấy recall. [Đánh giá VisA](reports/ANOMALY_EVAL.md)

## Thị giác cổ điển

### 08. Vì sao chọn Golden Sample cho DeepPCB?

Mỗi ảnh kiểm tra có mẫu cùng vùng bo. Sau căn chỉnh, sai khác cho bằng chứng tự giải thích mà không cần hộp huấn luyện. Phương pháp nhạy với ảnh mẫu sai FOV, sai pose, nhiễu quang học và khác biệt normal. [Golden inspector](../vision/golden/inspector.py)

### 09. ORB, AKAZE, Lowe ratio và RANSAC làm gì?

ORB/AKAZE tạo keypoint và descriptor nhị phân. Matcher Hamming so khoảng cách, Lowe ratio bỏ cặp khớp mơ hồ so với ứng viên kế tiếp. RANSAC giữ tập inlier phù hợp với homography. ECC có thể tinh chỉnh dựa trên tương quan ảnh. [Căn chỉnh](../vision/alignment/registration.py)

### 10. Vì sao cần fallback và quality gate?

Vùng ít texture hoặc họa tiết lặp có thể thiếu inlier tốt. So khớp mẫu có thể phục hồi dịch chuyển rõ. Phase correlation có thể khởi tạo ECC. Hệ thống kiểm tra hình học, tương quan, độ phủ và chất lượng inlier theo đường chạy để tránh áp dụng warp thiếu căn cứ. [Mã căn chỉnh](../vision/alignment/registration.py)

### 11. Dải dung sai cạnh hoạt động thế nào?

Lấy cực đại và cực tiểu của ảnh mẫu trong lân cận. Ảnh kiểm tra phải sáng hơn cực đại hoặc tối hơn cực tiểu đủ mức mới sinh bằng chứng. Dải này triệt chênh do lệch nhẹ ở mép nhưng có thể bỏ qua lỗi mảnh sát cạnh. Kiểm thử dựng dịch chuyển nhỏ cùng blob sáng và tối để kiểm tra cả hai cực tính. [Kiểm thử Golden](../tests/test_golden.py)

### 12. SSIM, morphology và contour có vai trò gì?

SSIM xét cấu trúc cục bộ. Chênh lệch cường độ cho biết chiều thay đổi. Opening làm sạch nhiễu nhỏ, closing lấp khoảng hở, contour cho hộp và diện tích ứng viên. Kernel và ngưỡng diện tích phải phù hợp độ phân giải và lỗi nhỏ nhất cần bắt. [Inspector](../vision/golden/inspector.py)

### 13. Tại sao F1 DeepPCB thay đổi mạnh khi giãn hộp?

Nhãn có lề và blob thực nhỏ. Với ORB, F1 hộp sát là **6,205%**, F1 theo hộp giãn để đối chiếu quy ước nhãn là **92,797%**, còn **93,503%** nhãn chứa ít nhất một tâm. Cả ba dùng cùng phát hiện. Kích thước giãn được chọn trên trainval và inspector giữ hộp sát. Lệnh `.venv/bin/python -m evaluation.golden_eval_deeppcb`. [JSON `test.orb.{strict,convention_matched,localization_hit_rate}`](../evaluation/reports/golden_deeppcb.json)

### 14. Tại sao khó dùng mẫu vàng cho PCB đã lắp ráp?

Linh kiện có chiều cao nên homography toàn bo không mô tả bóng đổ và chuyển vị biểu kiến ở mọi vị trí. Độ bóng mối hàn, dung sai linh kiện, đổi pose và ánh sáng có thể tăng sai khác trên bo tốt. Trung vị nhiều mẫu giúp giảm ngoại lệ nhưng có thể làm mềm chi tiết chuyển động nhỏ. [So sánh trên VisA](reports/CLASSICAL_VS_DL.md)

## Anomaly detection

### 15. PatchCore học gì từ ảnh normal?

Backbone trích embedding theo patch. Khi fit, reservoir lấy mẫu ứng viên và coreset chọn các điểm đại diện. Khi chạy, khoảng cách đến láng giềng normal gần nhất cho độ bất thường. Bản đồ điểm được nội suy để xem vùng nghi ngờ. [Mã PatchCore](../vision/anomaly/patchcore.py)

### 16. PaDiM khác PatchCore ở đâu?

PaDiM mô tả phân bố đặc trưng normal bằng trung bình và ma trận hiệp phương sai tại từng vị trí rồi dùng khoảng cách Mahalanobis. PatchCore giữ tập patch đại diện để tìm láng giềng. PaDiM phụ thuộc vào thống kê vị trí ổn định. PatchCore nhạy với mức bao phủ của bank. [PaDiM](../vision/anomaly/padim.py) · [PatchCore](../vision/anomaly/patchcore.py)

### 17. Điều gì xảy ra khi bank PatchCore quá nhỏ?

Dạng normal hiếm có thể thiếu hàng xóm, làm điểm tăng dù bo tốt. So sánh giữ bank rồi đổi reservoir, sau đó giữ reservoir và đổi bank cho thấy AUROC trung bình **0,8580 → 0,8736 → 0,9225** trên các cặp lớp/backbone dùng trong ablation. Tăng bank thêm chi phí artifact và tìm kiếm. [Lệnh và cách tổng hợp](reports/ANOMALY_EVAL.md#ablation-patchcore-và-nguyên-nhân) · [JSON `ablation_settings`, `results[].image_auroc`](../evaluation/reports/anomaly_visa_ablation.json)

### 18. Heatmap có phải xác suất hỏng ở từng pixel?

Heatmap là điểm suy ra từ embedding hoặc chênh lệch ảnh và có thể qua nội suy, làm mượt, chuẩn hóa. Màu nóng chỉ vùng đáng xem. Muốn nói xác suất hỏng cần phép hiệu chuẩn riêng và kiểm tra độ tin cậy. [Sinh bản đồ](../vision/anomaly/backbone.py) · [Chuẩn hóa](../vision/anomaly/calibration.py)

### 19. Vì sao pixel AUROC có thể cao nhưng bỏ sót bo?

Pixel AUROC chịu ảnh hưởng của nền lớn, vùng mask nhỏ và cách lấy mẫu. Quyết định bo dùng thống kê điểm và ngưỡng theo ảnh. So riêng vùng ROI, ảnh căn thành công và FRR/recall mức bo giúp tránh đánh đồng hai bài toán. [Đánh giá Golden VisA](reports/CLASSICAL_VS_DL.md)

### 20. Golden còn cạnh tranh được với deep learning ở đâu?

Trên VisA PCB2, Golden đạt AUROC ảnh **0,9342** với `.venv/bin/python -m evaluation.golden_eval_visa`. PatchCore ResNet-18 mở rộng đạt **0,9193** trên cùng split công khai trong lượt W4 ghi ở `command`. Golden có bằng chứng sai khác trực quan và dùng ít ảnh dựng mẫu. Cần so cả độ trễ căn chỉnh, FRR và độ nhạy ở ngưỡng đã khóa. [Golden JSON `results[class=pcb2].test_image_auroc`](../evaluation/reports/golden_visa.json) · [W4 JSON `results[class=pcb2,method=patchcore,backbone=resnet18].image_auroc`](../evaluation/reports/anomaly_visa.json)

## YOLO, huấn luyện và benchmark

### 21. Luồng YOLO của repo gồm những bước nào?

Chuẩn hóa nhãn sang định dạng YOLO, chia tập, huấn luyện và lưu config/seed, export ONNX, rồi kiểm tra bằng adapter triển khai. ONNX inference thực hiện tiền xử lý và hậu xử lý tương ứng để hộp không bị sai do letterbox. [Hướng dẫn train](TRAINING.md) · [Adapter](../vision/detection/yolo_onnx.py)

### 22. Letterbox và tiling tác động ra sao đến lỗi nhỏ?

Letterbox duy trì tỷ lệ nhưng giảm kích thước lỗi khi thu ảnh về input. Tiling giữ nhiều pixel cho mỗi lỗi, và phần tile chồng nhau giảm nguy cơ mất lỗi ở đường cắt. Sau dự đoán phải đổi hộp về ảnh gốc, ghép trùng giữa tile và đo thêm độ trễ. [Mã tiling](../vision/detection/tiling.py)

### 23. Confidence threshold, NMS IoU và match IoU khác nhau thế nào?

Confidence threshold chọn các dự đoán đủ điểm. NMS IoU giúp loại hộp dự đoán trùng. Match IoU ghép dự đoán với nhãn trong evaluator. Em ghi ba tham số riêng vì mỗi tham số thay đổi một khâu. [Evaluator](../evaluation/detection_eval.py)

### 24. Huấn luyện YOLO đầy đủ cho thấy điều gì?

YOLO11n huấn luyện **120 epoch** trên Kaggle cho ONNX CPU mAP@50 **0,9674** trên DeepPCB official, so với **0,8868** của bản chạy thử 4 epoch. Nhưng mAP cao chưa đủ: ở ngưỡng 0,25, **30,0%** ảnh mẫu tốt vẫn có dự đoán, tức bị loại oan. mAP đo khả năng xếp hạng, còn trạm cần một ngưỡng vận hành. [Báo cáo](reports/DETECTION_EVAL.md) · [JSON `onnx_inspector.ap.map50`, `onnx_inspector.negative_templates`](../evaluation/reports/detection_deeppcb_yolo11n_official.json)

### 25. Chọn ngưỡng vận hành thế nào cho trung thực?

Em quét ngưỡng trên tập **validation** (100 ảnh lỗi + 100 mẫu tốt), chọn ngưỡng có loại oan thấp nhất mà ảnh lỗi bị lọt ≤ 1%, rồi mới chấm test đúng một lần. YOLO11n chọn **0,80**: trên test loại oan **4,0%**, ảnh lỗi bị lọt **2/500**, nhưng recall theo hộp giảm còn **0,7666**. Mỗi ảnh DeepPCB có nhiều lỗi nên mức ảnh trông tốt hơn mức hộp; với bo thật ít lỗi, em ưu tiên đọc số theo hộp. Vì vậy detector đi kèm golden sample và REVIEW, không tự cho PASS. [JSON `validation_sweep`, `test.chosen`](../evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json)

### 26. INT8 có mặc định nhanh hơn FP32?

Kernel, kiểu lượng tử hóa và backend quyết định tốc độ. Trên benchmark smoke **640 px**, P95 ONNX CPU FP32 **82,39 ms**, còn ONNX CPU INT8 động **135,91 ms**. Cần so AP, p95 và bộ nhớ trên đích, với warmup và cùng input. [Lệnh benchmark](reports/BENCHMARK.md) · [JSON `results[imgsz=640,backend=ort_cpu_fp32|ort_cpu_dynamic_int8].latency_ms.total.p95`](../benchmarks/reports/detector_benchmark.json)

## Công nghiệp, PLC và safety

### 27. Tóm tắt handshake Modbus như thế nào?

PLC server phát `PART_ID` và trigger ở AUTO. Vision client ghi BUSY, xử lý, gửi result kèm ACK_PART_ID rồi báo COMPLETE. PLC đối chiếu ID và gửi RESULT_ACK. Vision xóa trạng thái hoàn tất và trở về READY. [Giao tiếp PLC](PLC_INTERFACE.md)

### 28. Tại sao cần cả heartbeat và deadline?

Heartbeat xác nhận đối tác giao tiếp còn sống. Deadline giới hạn thời gian chờ một bo. Một tiến trình còn heartbeat vẫn có thể xử lý quá hạn. Kết quả muộn phải được kiểm tra lại theo trigger, ID và phiên trước khi trả. [Station](../industrial/plc/station.py)

### 29. Làm sao xử lý trigger lặp?

Cache cho phép phát lại kết quả của đúng lượt trong phiên còn liên tục, tránh đo và ghi lần nữa. Khi PLC ngắt, restart hoặc mất heartbeat, cache cũ phải hết hiệu lực. Quy ước ID trong cùng phiên cần được PLC đảm bảo. [Kiểm thử restart và duplicate](../tests/test_station.py)

### 30. REVIEW, REJECT và an toàn máy có liên hệ gì?

REVIEW là hướng giữ bo để xác minh chất lượng, có thể được tích hợp vào đường reject/manual check. E-stop và thiết bị bảo vệ cần mạch safety độc lập được đánh giá phù hợp. HMI, AI và Modbus chất lượng chỉ thuộc đường kiểm tra sản phẩm trong nguyên mẫu. [Giao tiếp PLC](PLC_INTERFACE.md)

### 31. Timeout camera và timeout PLC khác nhau như thế nào?

Timeout camera nghĩa không lấy được ảnh trong hạn acquisition, nên pipeline có thể ghi `REVIEW` với lỗi camera. Timeout PLC nghĩa không nhận được kết quả hợp lệ cho lượt đang chờ, nên simulator phân loại reject dù vision có thể trả muộn. [Kiểm thử tích hợp](../tests/test_integration_line.py)

### 32. Phân biệt part ID, serial và FOV?

Part ID gắn với một lượt trigger. Serial gắn với nhận dạng bo để theo vết qua nhiều lượt. FOV (*field of view*) chọn vùng chụp hoặc mẫu tương ứng. Cùng serial có thể qua recheck và part ID có thể tái sử dụng sau restart theo quy ước tích hợp. [Mô hình context](../core/models.py) · [Golden library](../vision/golden/library.py)

## SMT/AOI và kỹ thuật quy trình

### 33. SPI, pre-reflow AOI và post-reflow AOI khác nhau ra sao?

SPI đo lượng, chiều cao và vị trí lớp kem sau in. Pre-reflow AOI có thể kiểm tra linh kiện sau gắp đặt. Post-reflow AOI xem trạng thái sau nung, gồm linh kiện và mối hàn nhìn thấy. Chọn điểm đo theo lỗi và phản hồi cần thiết. [Tài liệu kỹ thuật Omron](https://www.omron.com/global/en/technology/omrontechnics/vol51/001.html)

### 34. Kể vài lỗi sau reflow và cách xác minh?

Bridge là cầu hàn giữa hai vùng dẫn. Tombstone là linh kiện dựng đầu. Lệch hoặc thiếu linh kiện ảnh hưởng vị trí hay kết nối. Em đối chiếu ảnh, vị trí, tiêu chí sản phẩm và, nếu cần, với đo điện hay AXI. [Hạng mục AOI của JUKI](https://www.juki.co.jp/smt/en/products/rv-2-3dhl/)

### 35. IPC-A-610 có các class tổng quát nào?

Class 1 là sản phẩm điện tử phổ thông, Class 2 là thiết bị phục vụ chuyên dụng, Class 3 là sản phẩm đòi hỏi hiệu năng cao hoặc môi trường khắc nghiệt. Yêu cầu sản phẩm và phiên bản tiêu chuẩn áp dụng quyết định tiêu chí cụ thể. SmartAOI chưa được xác nhận theo các tiêu chí này. [Phân loại tổng quát của IPC](https://www.ipc.org/TOC/IPC-A-610E.pdf)

### 36. False call và escape ảnh hưởng xưởng ra sao?

False call giữ bo tốt, tăng công review và có thể giảm throughput. Escape để bo lỗi qua trạm, tăng rủi ro chất lượng. Em thống nhất ai xác nhận nhãn, đơn vị đo, mức rủi ro theo loại lỗi và cách xử lý review. [Cách đọc chỉ số](PROJECT_EXPLAINED.md#đọc-kết-quả-đánh-giá-như-kỹ-sư)

### 37. Camera và ánh sáng quan trọng thế nào?

Chọn độ phân giải theo kích thước lỗi cần bắt. Giữ đồ gá, khoảng cách, exposure, chiếu sáng và fiducial ổn định để ảnh giữa các bo so được. Lỗi khuất dưới thân package cần phép kiểm tra khác như AXI. [Luồng SMT, Melexis](https://media.melexis.com/-/media/files/documents/application-notes/handling-and-assembly/guidelines-surface-mount-technology-smt-soldering-application-note-melexis.pdf)

### 38. FPY và Pareto giúp ME/PE/TE/AME làm gì?

FPY đo tỷ lệ serial qua ngay lượt đầu. Pass rate đếm theo lượt. Pareto đếm lỗi theo loại để ưu tiên điều tra. Em dùng ảnh và nhóm ca/lot để đặt giả thuyết rồi đối chiếu dữ liệu công đoạn, vì biểu đồ tần suất không xác định nguyên nhân. [KPI](../database/kpi.py) · [Phân tích công đoạn, Omron](https://www.omron.com/global/en/technology/omrontechnics/vol51/001.html)

## Phần mềm, dữ liệu và kiểm thử

### 39. Vì sao dùng worker, queue giới hạn và Qt signals?

Inference, I/O và DB có thể chặn. Service xử lý nền và đưa kết quả qua Future hoặc listener. Queue giới hạn làm quá tải hiện rõ ở điểm submit. Qt bridge chuyển tín hiệu đến GUI để cập nhật widget trong đúng luồng. [InspectionService](../app/services/inspection_service.py) · [Qt bridge](../app/gui/bridge.py)

### 40. Tại sao dùng SQLite, và dữ liệu nào cần để truy xuất?

SQLite đơn giản cho trạm cục bộ. Mỗi lượt cần ID, serial, sản phẩm, ca, recipe/hash, phiên bản model, verdict, lý do, ảnh và hộp. Với nhiều trạm ghi đồng thời cần đánh giá DB server, đồng bộ và retry. [Schema](../database/models.py) · [Lưu trữ và export](DATABASE.md)

### 41. Vì sao DB lỗi cũng là fail-safe?

`PASS` thiếu dữ liệu lưu khiến mất bằng chứng, truy xuất và kiểm toán. Pipeline hạ `PASS` thành `REVIEW` nếu persist lỗi. Một `FAIL` giữ kết luận loại. Ca lỗi của repository và ca số không hữu hạn cần test riêng. [Persist](../core/inspection_pipeline.py) · [Kiểm thử](../tests/test_database.py)

### 42. OCR đọc nhầm serial được xử lý thế nào?

Ưu tiên mã hợp lệ, chuẩn hóa và kiểm tra regex. Khi có nhiều serial cạnh tranh cùng nguồn, giữ trạng thái chưa xác định. Dữ liệu tổng hợp cho exact match OCR **89,56%** theo lệnh trong tài liệu OCR, chưa có xác nhận cho nhãn bẩn hoặc khắc laser trên bo thật. [Lệnh đo](OCR.md#chạy-thử-và-đánh-giá) · [JSON `simulated`, `overall.ocr.exact_match_rate`](../evaluation/reports/ocr_synthetic.json)

### 43. Số test và demo chứng minh gì?

Lần chạy `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q` in `315 passed in 29.97s`. Đây là bằng chứng chức năng trên repo và môi trường đã chạy. Demo mô phỏng kiểm tra tích hợp trigger, verdict và lưu DB. Độ tin cậy sản xuất cần bài nghiệm thu riêng. [Kiểm thử tích hợp](../tests/test_integration_line.py) · [Lệnh demo và log mẫu](DEMO_VIDEO_SCRIPT.md)

### 44. Khi line stop mà inference đang chạy thì sao?

Chặn lượt mới, đợi lượt in-flight hoàn tất trong hạn, rồi đóng camera/client. Bộ đếm được giảm trong `finally` để cả đường lỗi đều báo xong. Nếu hết hạn, log phản ánh tình trạng. Một Future timeout không bảo đảm tác vụ bên dưới đã bị hủy. [LineRunner](../app/services/line_runner.py) · [Test race](../tests/test_integration_line.py)

## Câu hỏi hành vi

### 45. Tell me about a bug you found.

Em có thể dùng ca DeepPCB nếu đã trực tiếp tham gia. Tình huống là IoU thấp dù ảnh cho thấy blob nằm đúng vùng. Hành động là xem nhãn, đo riêng sai lệch cạnh và kiểm tra trung tâm phát hiện. Kết quả là thêm dung sai, giữ hộp sát và công bố thêm phép chấm theo quy ước nhãn. Bài học là xác minh hợp đồng nhãn và đơn vị đo trước khi đổi thuật toán. [Phân tích và số liệu](reports/GOLDEN_EVAL.md)

### 46. Tell me about a failure you would escalate.

Chọn ca PLC dùng lại ID nếu có thể giải thích. Một kết quả PASS cũ cho bo chưa chụp là lỗi nghiêm trọng. Tái hiện restart/reconnect, phân biệt phiên bằng epoch, bỏ cache và kết quả đang bay từ phiên cũ, rồi thêm hồi quy. Nêu rõ vai trò mình và phần đã được team xác nhận. [Kiểm thử station](../tests/test_station.py)

### 47. Khi review phát hiện score NaN lọt PASS, em làm gì?

Tái hiện bằng score NaN trên đường quyết định và kiểm tra bản ghi DB sau lỗi. Thêm kiểm tra hữu hạn trước luật confidence để chế độ lỗi đưa bo sang REVIEW hoặc FAIL. Kiểm tra thêm vô cực và confidence ngoài miền. [Luật decision](../core/decision_engine.py) · [Kiểm thử decision](../tests/test_decision_engine.py)

### 48. Em ưu tiên gì nếu chỉ còn thời gian cho một lần chạy thử?

Em chọn một mã bo, một đường xử lý đã hiểu và một tiêu chí đạt có thể đo. Trước hết kiểm tra bo tốt, bo lỗi và đường lỗi hệ thống bằng cùng dữ liệu có nhãn. Sau đó ghi log, build và recipe để tái hiện. Phần câu hỏi còn mở được ghi như việc cần đo thêm. [Kịch bản](DEMO_VIDEO_SCRIPT.md) · [Giới hạn](PROJECT_EXPLAINED.md#nếu-đưa-sang-nhà-máy-điện-tử)
