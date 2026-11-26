# Đọc nhãn và truy xuất số sê-ri

SmartAOI đọc mã QR, mã vạch hoặc chữ in trong vùng nhãn. Pipeline lấy số sê-ri từ `InspectorOutput.extra["serial"]`, ưu tiên số sê-ri đã có trong ngữ cảnh, rồi lưu kết quả để truy xuất bằng `InspectionRepository.by_serial(serial)`. Khi recipe yêu cầu số sê-ri và cả ngữ cảnh lẫn OCR đều không cung cấp được số, bộ quyết định thêm lý do `MISSING_SERIAL` và trả `REVIEW` nếu phép kiểm tra chưa có điều kiện `FAIL`. Lỗi đọc ảnh hoặc lỗi engine nhận `ok=False` và mã lỗi để bộ quyết định áp dụng `on_system_error`.

## Bật trong recipe

```yaml
inspectors:
  ocr: true
  ocr_roi: label
rois:
  - name: label
    x: 120
    y: 80
    w: 480
    h: 156
rules:
  require_serial: true
```

Đây là tọa độ minh họa. `ocr_roi` trỏ đến một ROI đang bật và nằm trọn trong ảnh. Giá trị `null` hoặc bỏ trường này sẽ dùng toàn ảnh. Hãy bố trí ROI bao quanh nhãn và giữ vùng trắng quanh mã. Tọa độ đa giác trong kết quả inspector tính theo pixel ảnh đầu vào. Với ảnh acquisition chưa căn chỉnh, đặt vùng nhãn theo tọa độ ảnh acquisition mà pipeline đưa vào inspector.

`SerialPolicy` so khớp regex trên toàn chuỗi sau khi chuyển thành chữ hoa và bỏ khoảng trắng. Hai mẫu mặc định chấp nhận tiền tố chữ kèm dãy số, có thể ngăn bằng dấu gạch, và chuỗi toàn chữ số. Truyền `SerialPolicy(patterns=[r"PCB-[0-9]{6}"])` cho `OcrInspector.from_recipe()` để giới hạn theo định dạng sản phẩm. Với chữ OCR, các cặp O/0, I/1, S/5 và B/8 chỉ được sửa tại vị trí regex buộc dùng chữ hoặc số. QR và barcode chỉ chịu chuẩn hóa khoảng trắng và kiểu chữ.

Một sê-ri hợp lệ từ mã có ưu tiên hơn chữ OCR. Nếu có nhiều mã chứa các sê-ri hợp lệ khác nhau, hoặc OCR một mình cho nhiều sê-ri hợp lệ khác nhau, kết quả để trống và có `reason`. Với `prefer="text"`, nguồn được ghi là `text` khi đúng một sê-ri OCR xác nhận cùng giá trị với mã. Khi hai nguồn mâu thuẫn, mã vẫn có ưu tiên.

## Các loại mã

| Loại mã | Khả năng trong bản OpenCV đang dùng |
| --- | --- |
| QR | Đọc được bằng bộ giải QR chuẩn và ArUco. Có thể thu nhiều mã từ một ảnh. |
| EAN-13 | Đọc được và có phép thử cùng QR trên nhãn tổng hợp. |
| EAN-8 | Đọc được, xác nhận bằng mẫu tổng hợp có cung cấp vùng mã cho OpenCV. |
| UPC-A | Đọc được từ biểu diễn EAN-13 có số 0 đầu. OpenCV trả `UPC_A` và giá trị UPC-A. |
| UPC-E | Mẫu tổng hợp có cung cấp vùng mã vẫn không giải được. Mã nguồn của bản này chỉ đăng ký bộ giải EAN-13 và EAN-8. |
| Code 128, Code 39, Data Matrix | Chưa được hỗ trợ bởi các bộ giải OpenCV được dùng ở đây. |

Phép thử tương thích nằm trong `tests/test_ocr.py`. Định dạng UPC-A được chuẩn hóa bởi OpenCV trước khi SmartAOI đối chiếu regex, nên regex cho UPC-A cần dùng độ dài do bộ giải trả về. [Mã nguồn BarcodeDetector của OpenCV 4.14.0](https://github.com/opencv/opencv/blob/4.14.0/modules/objdetect/src/barcode.cpp#L61-L67)

Đường giải mã dùng ảnh xám rồi thử các biến thể phóng to, CLAHE, Otsu và xoay vuông góc trong thời gian còn lại. Bộ đọc trả các mã đã giải được trước hạn. Một lời gọi native OpenCV đang chạy có thể hoàn tất sau khi bộ đọc đã trả về, và ảnh tiếp theo chỉ được dùng thời gian còn lại sau khi chờ worker. Đây là giới hạn chờ phía Python, còn OCR chữ dùng thời gian suy luận riêng.

## API và tệp

| Tệp | API |
| --- | --- |
| `vision/ocr/codes.py` | `read_codes(image: np.ndarray, budget_ms: float = 60.0) -> list[CodeResult]`. `CodeResult` mang loại mã, symbology, payload, đa giác và confidence nếu bộ giải có cung cấp. |
| `vision/ocr/text_ocr.py` | `read_text(image: np.ndarray, roi: BBox \| None = None) -> list[TextLine]` và `warmup() -> None`. Engine RapidOCR dùng chung và nạp khi cần. |
| `vision/ocr/serial.py` | `SerialPolicy(patterns, prefer="code")` và `extract_serial(codes: list[CodeResult], text_lines: list[TextLine], policy: SerialPolicy) -> SerialRead`. |
| `vision/ocr/inspector.py` | `OcrInspector.from_recipe(recipe: Recipe, root: Path, policy: SerialPolicy \| None = None) -> OcrInspector` và `inspect(image: np.ndarray, context: InspectionContext) -> InspectorOutput`. |
| `vision/ocr/_image.py` | Kiểm tra ảnh và chuyển đổi tọa độ dùng nội bộ. |
| `scripts/make_label_samples.py` | `make_label(serial: str, include_ean13: bool = False) -> np.ndarray` và `paste_label(board: np.ndarray, label: np.ndarray, margin: int = 12) -> np.ndarray`. |
| `tests/test_ocr.py` | Kiểm thử bộ đọc, chuẩn hóa, ROI, cách xử lý lỗi và chuyển số sê-ri vào pipeline. |
| `evaluation/ocr_eval_synthetic.py`, `evaluation/reports/ocr_synthetic.json` | Bài đo tổng hợp và kết quả theo từng nhiễu. |

## Chạy thử và đánh giá

```bash
.venv/bin/python scripts/make_label_samples.py
.venv/bin/python scripts/make_label_samples.py --ean13
.venv/bin/python -m pytest -q tests/test_ocr.py
.venv/bin/ruff check vision/ocr evaluation/ocr_eval_synthetic.py scripts/make_label_samples.py tests/test_ocr.py
.venv/bin/ruff format --check vision/ocr evaluation/ocr_eval_synthetic.py scripts/make_label_samples.py tests/test_ocr.py
timeout --foreground 12m .venv/bin/python -m evaluation.ocr_eval_synthetic --labels 200 --seed 2026 --output evaluation/reports/ocr_synthetic.json
```

Script demo ghi PNG vào `assets/labels/` mặc định. Tên tệp và chữ `SYNTHETIC` trên nhãn đánh dấu dữ liệu tổng hợp. Với `--ean13`, mã QR, EAN-13 và dòng chữ đều mang cùng giá trị. Chế độ này dùng một dãy số tổng hợp có số kiểm tra EAN-13 hợp lệ.

Bài đo dùng seed cố định và áp dụng từng tình huống cho mọi bộ nhãn. Đường QR nhận toàn ảnh nhãn QR và chữ. Đường barcode nhận ảnh vạch EAN-13 riêng. Đường OCR nhận vùng chữ cắt từ nhãn và chấm sau chuẩn hóa. Các tình huống gồm ảnh sạch, Gaussian blur, nhiễu Gaussian, xoay, đổi tỉ lệ, giảm tương phản, nén JPEG và tổ hợp các phép biến đổi. Độ trễ được đo sau warmup cho từng lời gọi bộ đọc mã OpenCV hoặc cho bước đọc và chuẩn hóa chữ. [Báo cáo JSON](../evaluation/reports/ocr_synthetic.json)

Lệnh trên chạy `evaluation/ocr_eval_synthetic.py` với 200 bộ nhãn tổng hợp và 8 tình huống, tương ứng 1.600 lượt cho mỗi đường đọc. Bảng ghi số chuỗi khớp chính xác và độ trễ trên toàn bộ lượt đo.

| Đường đọc | Số lượt khớp chính xác | Tỷ lệ khớp | Trung bình (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| QR | 1.285 / 1.600 | 80,31% | 60,20 | 60,28 |
| EAN-13 | 920 / 1.600 | 57,50% | 60,18 | 60,26 |
| Sê-ri OCR | 1.433 / 1.600 | 89,56% | 97,89 | 155,12 |

Trên ảnh sạch, tỷ lệ khớp của QR, EAN-13 và OCR lần lượt là 100,00%, 55,50% và 85,00%. Khi áp dụng đồng thời mọi biến đổi, các tỷ lệ tương ứng là 13,50%, 20,50% và 75,50%. Báo cáo JSON lưu tỷ lệ và độ trễ cho từng tình huống. [Báo cáo JSON](../evaluation/reports/ocr_synthetic.json)

## Giới hạn và triển khai thật

Bài đo chỉ dùng nhãn tổng hợp. Hiệu năng trên nhãn gắn PCB thật, ký tự khắc laser, bề mặt phản quang hoặc nhãn bẩn chưa được đo. Cần đo lại trên từng loại bo và từng họ nhãn để chọn ngưỡng chấp nhận và thời gian chờ phù hợp với nhịp dây chuyền. Hãy kiểm tra quy tắc số sê-ri theo sản phẩm, nhất là khi có nhiều nhãn trong cùng ảnh.

Với trạm thật, ưu tiên camera đọc mã chuyên dụng hoặc đầu đọc công nghiệp có kích hoạt đồng bộ, chiếu sáng khuếch tán hoặc góc thấp theo vật liệu, và thử trên nhãn có độ tương phản thấp ngay tại vị trí lắp. Data Matrix thường gặp trên PCB và nhãn khắc trực tiếp. Có thể bổ sung adapter libdmtx hoặc đầu đọc thương mại hỗ trợ Data Matrix, rồi đưa chuỗi và đa giác vào cùng hợp đồng `CodeResult`. [libdmtx](https://github.com/dmtx/libdmtx)
