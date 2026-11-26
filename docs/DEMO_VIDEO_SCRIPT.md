# Kịch bản quay màn hình SmartAOI

**Thời lượng dựng 4 phút 30 giây.** Dùng tiếng Việt và giữ nhãn **MÔ PHỎNG** hoặc `[SIMULATED]` trong cảnh có line, PLC và lỗi được tiêm. Câu chuyện dành cho các nhà máy điện tử nói chung.

## Chuẩn bị ngoài giờ quay

Chạy từ repo. Mở video với dữ liệu riêng để bảng KPI khỏi trộn với các lượt cũ. Các lệnh sau dùng dữ liệu đã có trên máy, đường dẫn tạm và PLC loopback từ cấu hình mặc định. Đóng mọi bản SmartAOI đang chạy cùng cổng trước khi bắt đầu.

```bash
cd '/home/hau/Màn hình nền/Quanta/SmartAOI'
DEMO_DIR=$(mktemp -d /tmp/smartaoi-portfolio.XXXXXX)
printf '%s\n' "$DEMO_DIR"
export SMARTAOI_DB_URL="sqlite:///$DEMO_DIR/smartaoi.db"
export SMARTAOI_DATA_DIR="$DEMO_DIR/data"
test -s datasets/processed/demo_deeppcb/manifest.json ||
  .venv/bin/python scripts/build_demo_assets.py
```

Khởi chạy GUI từ shell này để giữ biến môi trường. Dùng một terminal phụ cho các phần đọc tài liệu hoặc chuyển cửa sổ trong video. Khi chạy lệnh ghi DB từ terminal phụ, đặt lại hai biến môi trường theo `DEMO_DIR` đã in ở terminal chính. Chọn OBS hoặc công cụ quay sẵn có. Bắt đầu quay sau khi đã mở đủ cửa sổ và sắp xếp bố cục.

## 00:00–00:25 · Mở bài và bối cảnh SMT

Hiện sơ đồ luồng SMT và tên dự án. Lệnh tạo khung hình trong terminal.

```bash
sed -n '1,18p' docs/ARCHITECTURE.md
```

**Lời thoại.** “Ở dây chuyền SMT, sau khi gắn linh kiện và hàn reflow, AOI tìm các bất thường nhìn thấy trên bo. SmartAOI là nguyên mẫu trạm kiểm tra. Demo sử dụng ảnh dữ liệu, PLC và băng tải mô phỏng để trình diễn cách giữ bằng chứng cho từng quyết định.”

## 00:25–00:50 · Kiến trúc

Hiện sơ đồ phân lớp và luồng một sản phẩm.

```bash
sed -n '/^## 2\./,/^## 4\./p' docs/ARCHITECTURE.md
```

**Lời thoại.** “PLC cung cấp mã lượt và trigger. Camera đưa ảnh vào service. Recipe chọn inspector và luật quyết định. Station gửi lại kết quả có ID xác nhận, còn người vận hành xem ảnh và lịch sử. Format này cho phép đổi nguồn ảnh hoặc model và giữ chung luồng xử lý.”

## 00:50–01:40 · Line mô phỏng đang chạy

```bash
.venv/bin/python -m app.gui.main --start-line deeppcb --lang vi
```

Trong GUI, chọn **Kiểm tra trực tiếp**. Cho hiện nhãn mô phỏng, trạng thái, mã sản phẩm, kết luận và danh sách ảnh gần đây. Đợi có một PASS và một FAIL để dùng trong cảnh sau. **DeepPCB · PCB trần** dùng recipe Golden Sample với ảnh mẫu theo FOV. Camera/PLC đang chạy bằng simulator.

**Lời thoại.** “Mỗi bo có một lượt riêng. Ảnh được căn với mẫu đúng vùng quan sát. Inspector trích vùng bất thường và Decision Engine áp luật từ recipe. Mã lượt liên kết ảnh, quyết định và trạng thái trả cho PLC.”

## 01:40–02:15 · Chi tiết và heatmap

Giữ GUI đã khởi chạy. Trên **Kiểm tra trực tiếp**, chọn thumbnail FAIL trong **Kết quả gần đây**. Bật **Hộp lỗi** và **Bản đồ nhiệt**, rồi bấm một hàng lỗi nếu cần khoanh vùng hình ảnh. Có thể mở **Lịch sử**, chọn cùng lượt và xem tab **Chi tiết** để thấy phiên bản model, lý do và thông tin lưu.

**Lời thoại.** “Hộp khoanh vùng phát hiện trong tọa độ ảnh đầu vào. Bản đồ nhiệt đang minh họa sai khác với mẫu. Người xem có thể đối chiếu nó với ảnh, loại lỗi và lý do kết luận.”

Nếu phiên quay chưa có thumbnail FAIL, dừng line rồi dùng lệnh sau để tạo ví dụ từ mục lỗi đã có trong manifest. Lệnh ghi kết quả vào DB demo. Sau đó quay tab **Lịch sử** và mở lượt thông qua danh sách. Tab này dùng ảnh đã lưu.

```bash
.venv/bin/python -m app.cli inspect \
  datasets/raw/deeppcb/PCBData/group44000/44000/44000059_test.jpg \
  --recipe deeppcb_demo --fov 44000059
```

## 02:15–03:10 · PLC, lỗi tiêm và fail-safe

Khi line còn chạy, mở **PLC**. Chỉ vào `PLC_TRIGGER`, `PART_ID`, `VIS_RESULT`, `ACK_PART_ID`, `PLC_RESULT_ACK` và timeline. Cột thanh ghi được lấy mẫu, nên ACK ngắn có thể xuất hiện rõ hơn trong timeline. Trong **Tiêm lỗi · chỉ mô phỏng**, bấm **Dừng heartbeat 3 s** và cho thấy trạng thái hoặc log mất heartbeat rồi hồi phục. Nếu đang ở phương án dự phòng và line đã dừng, quay lại trang **Kiểm tra trực tiếp**, bấm **Bắt đầu** trước thao tác PLC.

Để quay verdict fail-safe, vào **Kiểm tra trực tiếp**, bấm **Dừng**, đặt **Xác suất lỗi (%)** thành `100`, rồi bấm **Bắt đầu**. Sau khi thấy kết quả `REVIEW` với lý do lỗi camera, bấm **Dừng**. Hai thao tác minh họa hai tầng khác nhau là giao tiếp PLC và lỗi thu nhận ảnh.

Nếu cần đoạn terminal ngắn, dừng line trong GUI trước khi dùng đúng cổng của simulator.

```bash
.venv/bin/python -m app.cli --operator portfolio-fault demo \
  --line deeppcb --units 3 --cycle 0.8 --faults 1 --seed 0 --timeout 45
```

**Lời thoại.** “PLC xác nhận ID kết quả trước khi phân loại. Nút này gây mất heartbeat trên PLC mô phỏng. Với lỗi camera, ảnh hỏng hoặc timeout dẫn vào nhánh lỗi hệ thống và được lưu là REVIEW. Các cơ chế E-stop và bảo vệ người vận hành nằm ở thiết bị an toàn độc lập.”

## 03:10–03:45 · Phân tích, Pareto và xuất báo cáo

Giữ GUI hiện có, mở **Phân tích chất lượng**. Nếu cần, làm mới và chọn phạm vi chứa lượt vừa chạy. Cho thấy các số PASS/FAIL/REVIEW, đồ thị trend và Pareto. Trong **Lịch sử**, demo **Xuất Excel** hoặc **Xuất CSV**. Có thể dùng lệnh sau để sinh workbook có lịch sử, KPI và Pareto trong phiên demo.

```bash
.venv/bin/python -m app.cli report --out "$DEMO_DIR/history.xlsx"
```

**Lời thoại.** “Pareto đếm phát hiện theo loại để ưu tiên điều tra. FPY dựa trên lượt đầu của serial, còn pass rate tính theo số lượt. File xuất giữ dữ liệu để đối chiếu ảnh và quyết định.”

## 03:45–04:20 · Kết quả đo và giới hạn

Chuẩn bị trước hai cửa sổ hoặc chạy đoạn lọc JSON sau để hiện trực tiếp điều kiện của từng phép đo.

```bash
.venv/bin/python -c 'import json; from pathlib import Path; read=lambda name:json.loads(Path("evaluation/reports", name+".json").read_text()); g=read("golden_deeppcb")["test"]["orb"]; print("DeepPCB, Golden ORB, tight / convention F1:", g["strict"]["class_agnostic"]["f1"], g["convention_matched"]["class_agnostic"]["f1"]); a=next(r for r in read("anomaly_visa")["results"] if (r["class"],r["method"],r["backbone"])==("pcb1","patchcore","wide_resnet50_2")); print("VisA PCB1, PatchCore WRN, image AUROC:", a["image_auroc"]); d=read("detection_deeppcb_smoke"); print("YOLO smoke, epochs / good-template FRR:", d["training_run"]["training"]["epochs"], d["onnx_inspector"]["negative_templates"]["false_reject_rate"])'
```

**Lời thoại.** “DeepPCB có hộp nhãn chừa lề, nên mình công bố điểm hộp sát và điểm theo quy ước hộp nhãn riêng. VisA PCB1 cho thấy PatchCore Wide ResNet-50-2 đạt AUROC ảnh 0,9416. Checkpoint YOLO hiện là smoke ngắn, loại nhầm 52,40% ảnh mẫu tốt tại ngưỡng phép đo. Các số này đến từ dữ liệu công khai. Bước tiếp theo là thử bo thật theo lot, ánh sáng, nhịp dây chuyền và tiêu chí chất lượng đã thống nhất.” [Lệnh Golden và JSON `test.orb`](reports/GOLDEN_EVAL.md) · [Anomaly JSON `results[class=pcb1,method=patchcore,backbone=wide_resnet50_2].image_auroc`](../evaluation/reports/anomaly_visa.json) · [Lệnh YOLO và JSON `onnx_inspector.negative_templates`](reports/DETECTION_EVAL.md)

## 04:20–04:30 · Kết

```bash
sed -n '1,16p' docs/PROJECT_EXPLAINED.md
```

**Lời thoại.** “Repo có cách chạy, cấu hình, số liệu và kiểm thử. Phần mình muốn trao đổi sâu là cách tách lỗi hệ thống khỏi lỗi sản phẩm và thiết kế phép đo để biết khi nào một kết quả đủ tin cậy.” Hiện tên dự án và đường dẫn repo của mình.

## Đầu ra kiểm chứng

Trong một thư mục demo tạm sạch, đã chạy lần lượt các lệnh sau. Các lệnh headless và GUI cùng đọc DB qua biến môi trường ở phần chuẩn bị.

```bash
.venv/bin/python -m app.cli --operator portfolio-normal demo \
  --line deeppcb --units 20 --cycle 0.4 --timeout 60 >"$DEMO_DIR/normal.log" 2>&1
.venv/bin/python -m app.cli --operator portfolio-fault demo \
  --line deeppcb --units 3 --cycle 0.8 --faults 1 --seed 0 --timeout 45 >"$DEMO_DIR/fault.log" 2>&1
.venv/bin/python -m app.cli report --out "$DEMO_DIR/history.xlsx"
.venv/bin/python -c 'import sys; from openpyxl import load_workbook; print("workbook sheets:",load_workbook(sys.argv[1],read_only=True).sheetnames)' "$DEMO_DIR/history.xlsx"
QT_QPA_PLATFORM=offscreen .venv/bin/python -m app.gui.main --start-line deeppcb \
  --lang vi --screenshots "$DEMO_DIR/screens" --shot-delay-ms 300
.venv/bin/python -c 'import json,re,sys; from pathlib import Path; m=json.loads(Path("datasets/processed/demo_deeppcb/manifest.json").read_text()); expected={r["serial_number"]:("FAIL" if r["ground_truth"]["label"]=="defective" else "PASS") for r in m["items"]}; observed=re.findall(r"serial=(\S+) -> (PASS|FAIL|REVIEW)\b",Path(sys.argv[1]).read_text()); matched=sum(expected.get(serial)==result for serial,result in observed); passed=sum(v=="PASS" for _,v in observed); failed=sum(v=="FAIL" for _,v in observed); print(f"GT matches={matched}/{len(observed)}; PASS={passed}; FAIL={failed}")' "$DEMO_DIR/normal.log"
```

```text
GT matches=20/20; PASS=13; FAIL=7
[SIMULATED] part=   1 serial=None -> REVIEW    0.1 ms defects=1 SYSTEM_ERROR: camera: acquisition failed: SIMULATED corrupt dataset image
[SIMULATED] part=   2 serial=None -> REVIEW    0.1 ms defects=1 SYSTEM_ERROR: camera: acquisition failed: SIMULATED corrupt dataset image
[SIMULATED] part=   3 serial=None -> REVIEW    0.0 ms defects=1 SYSTEM_ERROR: camera: acquisition failed: SIMULATED dataset camera timeout
23 rows -> /tmp/smartaoi-phase8.KJiC3U/history.xlsx
workbook sheets: ['History', 'KPI', 'Pareto']
```

Lượt thường gồm ảnh tốt **tổng hợp** và ảnh lỗi **từ DeepPCB**. Kết quả khớp nhãn ở đây kiểm chứng dòng xử lý mô phỏng trên mẫu nhỏ. Log CLI theo sản phẩm và bản chụp bộ đếm PLC có thể lệch nhau ở lượt cuối do ACK chưa hoàn tất khi chụp thống kê. Trong lượt tập dượt offscreen, nút dừng heartbeat làm station chuyển `PLC_LOST` rồi hồi phục về `READY`. Lỗi camera xuất hiện với verdict `REVIEW`, và trang phân tích nạp được Pareto. Bộ kiểm thử tích hợp và các kiểm thử khác chạy bằng `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`, in `315 passed in 29.97s` trong lượt viết tài liệu. [Kiểm thử line](../tests/test_integration_line.py) · [Kiểm thử HMI vận hành](../tests/test_gui_ops.py)
