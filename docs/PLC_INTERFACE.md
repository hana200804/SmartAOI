# Giao tiếp PLC

PLC là Modbus TCP server và PC vision là client. Các địa chỉ dưới đây bắt đầu từ 0, mỗi holding register rộng 16 bit. Đọc qua hàm Modbus 03 và ghi qua 06 hoặc 16. Hai word của ID 32 bit được truyền theo thứ tự thấp trước, cao sau.

| Địa chỉ | Thanh ghi | Bên ghi | Ý nghĩa |
|---:|---|---|---|
| 0 | `PLC_HEARTBEAT` | PLC | Bộ đếm sống của PLC. |
| 1 | `VIS_HEARTBEAT` | Vision | Bộ đếm sống của station. |
| 2 | `PLC_TRIGGER` | PLC | Giá trị 1 báo sản phẩm đã vào vị trí kiểm tra. |
| 3–4 | `PART_ID_LO`, `PART_ID_HI` | PLC | ID sản phẩm. |
| 5 | `VIS_STATUS` | Vision | `READY=1`, `BUSY=2`, `COMPLETE=4`, `ERROR=8` (bitmask). |
| 6 | `VIS_RESULT` | Vision | `NONE=0`, `PASS=1`, `FAIL=2`, `REVIEW=3`. |
| 7 | `VIS_ERROR_CODE` | Vision | Mã lỗi trong `core.errors.ErrorCode`. |
| 8–9 | `ACK_PART_ID_LO`, `ACK_PART_ID_HI` | Vision | ID đi kèm kết quả. |
| 10 | `PLC_RESULT_ACK` | PLC | Giá trị 1 xác nhận đã nhận kết quả hoặc kết thúc lượt đã hết hạn. |
| 11 | `VIS_INSPECT_MS` | Vision | Thời gian kiểm tra tính bằng ms, giới hạn theo độ rộng thanh ghi. |
| 12 | `PLC_MODE` | PLC | `0` tự động, `1` thủ công hoặc bảo trì. |
| 13 | `PLC_ALARM` | PLC | `NONE=0`, `INSPECTION_TIMEOUT=1`, `VISION_HEARTBEAT_LOST=2`. |
| 14 | `RECIPE_ID` | PLC | Mã chọn recipe dành cho tầng tích hợp. |
| 15–31 | Dự phòng | | |

```mermaid
sequenceDiagram
    participant P as PLC và băng tải
    participant V as Station vision
    P->>V: PART_ID, TRIGGER=1 (AUTO)
    V->>P: VIS_STATUS=BUSY
    V->>V: inspect_fn(PART_ID)
    V->>P: RESULT, ERROR_CODE, INSPECT_MS, ACK_PART_ID
    V->>P: VIS_STATUS=COMPLETE | READY
    P->>P: Đối chiếu ACK_PART_ID và phân loại
    P->>V: TRIGGER=0, RESULT_ACK=1
    V->>P: VIS_STATUS=READY, VIS_RESULT=NONE
    P->>V: RESULT_ACK=0
```

## Thời gian và lỗi

Giá trị sau đây là mặc định cấu hình. Simulator nghe ở `127.0.0.1:5020`, đặt sản phẩm mới theo chu kỳ `1.5 s` khi line rảnh ở chế độ AUTO và cho phép tối đa `5000 ms` để nhận kết quả. Khi hết hạn, simulator hạ trigger, tăng bộ đếm timeout, đưa sản phẩm vào ngăn reject và tiếp tục chu kỳ. Simulator giữ RESULT_ACK cho đến khi vision xóa COMPLETE hoặc hết một khoảng chờ bằng timeout kiểm tra. ID sản phẩm mới giúp bỏ qua kết quả COMPLETE còn sót lại. MANUAL dừng phát sản phẩm mới và cho phép hoàn tất lượt đã phát.

Station đọc thanh ghi mỗi `20 ms` và tăng heartbeat mỗi `200 ms`, kể cả khi callback kiểm tra đang chạy. Khi heartbeat PLC đứng yên quá `2000 ms`, station chuyển sang `PLC_LOST` và đặt `VIS_STATUS=ERROR`. Simulator tăng heartbeat mỗi `200 ms`, và báo mất heartbeat vision sau khoảng thời gian lớn hơn giữa `250 ms` và bốn chu kỳ heartbeat của simulator. Bộ đếm heartbeat quay vòng theo thanh ghi 16 bit. Nếu cả hai điều kiện báo động cùng tồn tại, simulator ưu tiên mã mất heartbeat vision. Mã timeout còn hiệu lực cho đến khi lượt sản phẩm kế tiếp nhận được kết quả.

Lỗi transport khiến station chuyển sang `DISCONNECTED` và thử kết nối lại với backoff. Station đối chiếu trigger và ID đang hoạt động trước khi ghi kết quả để lượt đã hết hạn được loại khỏi handshake hiện hành. Simulator tiếp nhận handshake lặp một lần nữa mà không phân loại sản phẩm lần thứ hai.

## An toàn

Station xóa cache khi khởi động, khi phiên TCP thay đổi hoặc khi đi vào `PLC_LOST`. Kết quả vẫn đang xử lý ở phiên cũ bị loại khỏi handshake của phiên mới. Station chỉ phát lại kết quả khi trigger chứa cùng `PART_ID` vừa quan sát trong phiên liên tục, trước khi thấy ID khác. PLC phải cấp ID mới cho mỗi sản phẩm trong cùng phiên để station phân biệt sản phẩm mới với xung lặp.

| Mã vision | Ý nghĩa |
|---:|---|
| 0 | Không lỗi. |
| 10, 11 | Camera mất kết nối hoặc hết thời gian chờ. |
| 20, 21 | Ảnh không hợp lệ hoặc sai kích thước. |
| 30 | Căn chỉnh thất bại. |
| 40, 41 | Thiếu model hoặc suy luận thất bại. |
| 50 | Recipe không hợp lệ. |
| 60 | Lưu DB thất bại. |
| 70, 71 | Mất kết nối PLC hoặc hết thời gian. |
| 72 | Trigger trùng, ghi trong nhật ký sự kiện station. |
| 80 | Không đọc được serial. |
| 99 | Lỗi nội bộ, gồm ngoại lệ do callback kiểm tra. |

## Chạy mô phỏng và kết nối thiết bị

```bash
.venv/bin/python -m industrial.simulator --port 5020 --cycle 1.5
.venv/bin/python -m pytest -q tests/test_plc.py tests/test_station.py
```

`PlcSimulator.start()` và `stop()` điều khiển server và băng tải mô phỏng. Dùng `stats()` để đọc bộ đếm, `inject_duplicate_trigger()` để phát lại ID, `pause_heartbeat(seconds)` để ngừng heartbeat PLC tạm thời và `drop_connections()` để ngắt các phiên TCP đang mở. Simulator và log gắn nhãn SIMULATED. Dùng `PlcClient(host, port, unit_id, timeout_s, simulated=True)` khi kết nối mô phỏng. Simulator dùng unit ID mặc định trong `register_map.py`.

`StationController(client, inspect_fn, poll_ms=20, heartbeat_period_ms=200, heartbeat_timeout_ms=2000, dedupe_window=64)` nhận callback trả về `StationResult(result, error_code, inspect_ms)`. `on_event(callback)` nhận một `StationEvent` có trạng thái, mã, nội dung, ID sản phẩm, timestamp và `simulated` để tầng ứng dụng gắn nhãn ở HMI và DB. Callback nhận sự kiện trong luồng station. `stats()` trả số lượt hoàn tất callback, lượt trùng, lỗi, ID gần nhất và thời gian chu kỳ gần nhất của station.

Thiết bị thật cần thiết lập `simulated=False` và `allow_real_device=True` nếu địa chỉ nằm ngoài loopback. Xác nhận địa chỉ thanh ghi PLC, đơn vị thiết bị, mức trigger, thời gian và hướng phân loại trên thiết bị trước khi vận hành. Giao tiếp này xử lý tín hiệu chất lượng. E-stop, rèm quang và mạch bảo vệ phải dùng safety PLC hoặc relay an toàn được chứng nhận, độc lập với ứng dụng và model AI.
