# Lưu trữ và báo cáo kiểm tra

## Lược đồ

```mermaid
erDiagram
    inspections ||--o{ defects : contains
    inspections ||--o{ operator_reviews : receives
    inspections {
        int id PK
        string inspection_id UK
        string serial_number
        datetime started_at
        string verdict
        bool simulated
    }
    defects {
        int id PK
        int inspection_id FK
        string defect_type
        float confidence
    }
    operator_reviews {
        int id PK
        int inspection_id FK
        string operator
        string final_verdict
    }
    audit_log {
        int id PK
        datetime ts
        string entity
        string entity_id
    }
    system_events {
        int id PK
        datetime ts
        string component
        string code
    }
    schema_version {
        int id PK
        int version
    }
```

| Bảng | Dữ liệu | Chỉ mục ngoài khóa chính |
| --- | --- | --- |
| `inspections` | UUID hex, sản phẩm, serial, mã PLC, dây chuyền, trạm, ca, người vận hành, thời điểm bắt đầu UTC, thời gian xử lý, verdict AI, mã lỗi, lý do, recipe và phiên bản, hash cấu hình, phiên bản và thời gian từng inspector, điểm anomaly, độ tin cậy cao nhất, số lỗi, đường dẫn ảnh và cờ `simulated`. | UUID duy nhất, `serial_number`, `started_at`, `verdict`, tổ hợp `(serial_number, started_at)`. |
| `defects` | Phát hiện theo ảnh gốc gồm loại lỗi, độ tin cậy, hộp `x/y/w/h`, diện tích, nguồn, ROI và dữ liệu bổ sung. | `inspection_id`, `defect_type`. |
| `operator_reviews` | Các quyết định PASS hoặc FAIL của người vận hành đối với lượt REVIEW gốc, kèm thời điểm, tài khoản và ghi chú. | `inspection_id`. |
| `audit_log` | Thời điểm, người thực hiện, hành động, loại và mã thực thể, chi tiết JSON. | `ts`. |
| `system_events` | Thời điểm, mức log, thành phần, mã và nội dung. Thành phần gọi API ghi rõ thiết bị mô phỏng trong nội dung sự kiện. | `ts`. |
| `schema_version` | Phiên bản lược đồ của cơ sở dữ liệu mới. | |

Mỗi thao tác repository mở một phiên giao dịch riêng và trả dataclass cho UI. Kết quả và danh sách lỗi được ghi chung một giao dịch. Khi xóa lượt kiểm tra ở tầng SQL, khóa ngoại xóa theo các lỗi và quyết định của người vận hành. Quyết định của người vận hành được ghi cùng nhật ký thay đổi trong một giao dịch, còn verdict AI gốc tiếp tục dùng cho KPI.

SQLite dùng WAL, bật khóa ngoại trên mỗi kết nối và chờ khi cơ sở dữ liệu đang bận. Với tệp SQLite, luồng ghi và luồng đọc có kết nối riêng. Mỗi báo cáo đọc trong một giao dịch để các truy vấn của báo cáo thấy cùng ảnh chụp dữ liệu.

## Lịch sử và KPI

`HistoryFilter` hỗ trợ khoảng `[start, end)`, mã ca, mã sản phẩm, tên dây chuyền, verdict, loại lỗi, chuỗi con serial và cờ mô phỏng. Mốc thời gian có múi giờ được đổi sang UTC. Mốc thiếu múi giờ được hiểu là UTC. Lịch sử hiển thị mới nhất trước, còn truy xuất theo serial hiển thị theo thứ tự kiểm tra. Khóa chính dùng để phân định các lượt cùng thời điểm.

| Chỉ số | Cách tính |
| --- | --- |
| Tổng, PASS, FAIL, REVIEW | Đếm lượt kiểm tra trong bộ lọc, giữ verdict AI gốc. |
| Tỷ lệ PASS và REVIEW | Số lượt có verdict tương ứng chia cho tổng lượt. |
| Tỷ lệ lỗi | Số lượt có ít nhất một lỗi đã xác nhận chia cho tổng lượt. Lỗi xác nhận đạt cả ngưỡng giữ lỗi theo loại và `fail_confidence`, với nguồn khác `system`. |
| Thời gian trung bình và P95 | Dùng các giá trị `total_ms` đã ghi nhận. P95 nội suy tuyến tính giữa hai vị trí kề nhau trong dãy đã sắp xếp. Trả 0 cho cả hai chỉ số khi không có thời gian hợp lệ. |
| Thông lượng | Tổng lượt chia cho số giờ trong khoảng lọc. Nếu thiếu một cận, dùng thời điểm quan sát đầu hoặc cuối tương ứng. Khoảng không có độ dài cho thông lượng bằng 0. |
| FPY | Chọn các serial phân biệt, có nội dung trong bộ lọc. Tra lần kiểm tra đầu tiên trong lịch sử của mỗi serial, giữ bộ lọc mô phỏng nếu có. Chia số serial PASS ngay lần đầu cho tổng serial đã chọn. Trả `None` khi không có serial. |
| Pareto | Đếm các bản ghi phát hiện theo loại, bao gồm lỗi mức REVIEW và sự kiện dạng lỗi `system` nếu chúng được lưu trong `defects`. Sắp theo số lượng giảm dần, phân định bằng tên loại, rồi tính phần trăm lũy kế. Bộ lọc loại lỗi chỉ giữ loại được chọn trong Pareto. |
| Xu thế | Đếm tổng và các verdict theo giờ, ngày hoặc thời điểm bắt đầu ca. Giờ, ngày và lịch ca của báo cáo dùng UTC. Ca đi qua nửa đêm thuộc ngày bắt đầu ca. Kết quả chỉ chứa các khoảng có lượt kiểm tra. |

Truyền đúng recipe lúc lưu để ghi `config_hash` và tính lỗi xác nhận theo quy tắc thực tế. Khi caller chỉ có `InspectionResult`, hash được lưu là `NULL` và tỷ lệ lỗi dùng ngưỡng mặc định của `DecisionRules`. Mẫu dữ liệu mô phỏng và mẫu thật có thể được lọc bằng `simulated`. Khi tính FPY, dùng dải serial riêng cho dữ liệu mô phỏng để tránh trùng với serial thật.

Khi ghi lượt kiểm tra, số đo không hữu hạn được lưu dưới dạng SQL `NULL` hoặc JSON `null`. Lý do ban đầu được giữ nguyên thứ tự. Giá trị gốc của số đo được ghi thêm trong `reasons` hoặc `defects.extra.invalid_confidence`. Lượt kiểm tra vẫn xuất hiện trong lịch sử, với `confidence=None` cho lỗi thiếu điểm và ô trống cho giá trị vô hướng thiếu trong báo cáo.

## API tích hợp

- `DecisionEngine().decide(outputs, rules, *, required, critical_rois, serial_number) -> Decision`. Tiền tố lý do dành cho dịch giao diện, ví dụ `SYSTEM_ERROR`, `CRITICAL_DEFECT` và `MISSING_SERIAL`. `max_defect_count` áp dụng cho tổng lỗi xác nhận và mỗi `max_count` áp dụng riêng cho loại tương ứng.
  Lý do `INVALID_SCORE` ghi tên inspector có điểm không hợp lệ và dùng verdict theo `on_system_error`. Mã mặc định là `ErrorCode.MODEL_INFERENCE_FAILED`.
- `RecipeManager(recipes_dir, audit=None)` cung cấp `list()`, `load(name)`, `save(recipe, actor, bump="patch")` và `delete(name, actor)`. Có thể gọi `config_hash(recipe)` và `validate_paths(recipe, root)` qua module hoặc lớp. Lần lưu đầu giữ phiên bản khai báo. Mỗi lần sửa tạo phiên bản mới, giữ tệp cũ trong `.history/<name>/`. Callback `audit(actor, action, details)` được gọi sau thao tác tệp. Lỗi callback được báo cho caller, và giao dịch SQLite độc lập với thao tác tệp.
- `load_config(path=None) -> AppConfig` đọc YAML và áp dụng `SMARTAOI_DB_URL`, `SMARTAOI_DATA_DIR`. `save_config(cfg, path)` ghi YAML. `AppConfig.shift_for(when)` áp dụng lịch cấu hình cho giờ được biểu diễn trong `when`.
- `create_db(url) -> Database` khởi tạo lược đồ và `db.close()` giải phóng pool. `InspectionRepository(db, recipe=recipe).save_result(result) -> int` dùng được với giao diện lưu một tham số của pipeline. Có thể thay recipe theo lượt bằng `save_result(result, recipe=recipe)`.
- Repository đọc bằng `get(inspection_id)`, `query(filters, limit, offset)`, `count(filters)`, `by_serial(serial)`. Quyết định người vận hành dùng `add_review(inspection_id, operator, final_verdict, comment="")` và `reviews(inspection_id)`.
- Nhật ký dùng `log_event(level, component, code, message)`, `events(limit, level=None)`, `audit(actor, action, entity, entity_id, details)` và `audit_entries(limit, *, entity=None, entity_id=None, actor=None)`. Callback recipe có thể chuyển tiếp `repo.audit(actor, action, "recipe", details["name"], details)`.
- `KpiCalculator(db, config=cfg)` cung cấp `summary(filters)`, `pareto(filters)` và `trend(filters, bucket="hour")`. `export_csv(rows, path)` và `export_excel(rows, kpi, pareto, path)` nhận các dataclass đã đọc. Excel có các sheet `History`, `KPI` và `Pareto`.
- `ImageStore(base_dir).save(inspection_id, raw, annotated, when)` trả hai đường dẫn hoặc `None` cho từng ảnh. Ảnh PNG nằm dưới `<base_dir>/images/YYYYMMDD/<inspection_id>/` theo ngày UTC. API hiểu datetime thiếu múi giờ theo giờ cục bộ của máy. `purge_older_than(days)` xóa ảnh dưới các ngày UTC cũ hơn mốc giữ ảnh và trả số tệp ảnh đã xóa. Bản ghi kiểm tra vẫn giữ đường dẫn để truy xuất lịch sử.

## Nâng cấp sang PostgreSQL

1. Sao lưu SQLite và thư mục ảnh. Chuẩn bị PostgreSQL và driver Psycopg trong môi trường triển khai.
2. Đặt `SMARTAOI_DB_URL=postgresql+psycopg://...` qua cấu hình triển khai. Lược đồ dùng các kiểu SQLAlchemy tương thích SQLite và PostgreSQL, với nhánh SQL theo dialect cho nhóm thời gian.
3. Dùng `metadata.create_all` cho cơ sở dữ liệu mới. Dùng Alembic khi sửa lược đồ đã triển khai và chọn revision gốc tương ứng với `schema_version`. Ghi lại revision sau khi xác minh cấu trúc bảng.
4. Khi chuyển dữ liệu cũ, nhập lượt kiểm tra trước các bảng con, giữ khóa, thời điểm UTC, JSON và đường dẫn ảnh. Cập nhật các sequence PostgreSQL sau khi nhập. Đối chiếu số bản ghi, kiểm tra một số serial và thử ghi mới trước khi chuyển trạm.

`create_db` tự nâng lược đồ W2 từ phiên bản 1 lên phiên bản 2 trong giao dịch, cho phép `inspections.total_ms` và `defects.confidence` nhận `NULL`. SQLite cũ cần sao chép lại hai bảng. SQLite mới và PostgreSQL có cú pháp bỏ ràng buộc trực tiếp. [SQLite ALTER TABLE](https://www.sqlite.org/lang_altertable.html) · [PostgreSQL ALTER TABLE](https://www.postgresql.org/docs/current/sql-altertable.html)

W2 kiểm thử hành vi với SQLite dạng tệp và biên dịch lược đồ cùng truy vấn xu thế theo dialect PostgreSQL. Kiểm thử tích hợp PostgreSQL cần máy chủ và driver trong môi trường triển khai.

## Lệnh kiểm tra W2

```bash
.venv/bin/python -m pytest -q tests/test_decision_engine.py tests/test_recipe_manager.py tests/test_config.py tests/test_database.py
.venv/bin/ruff check core/decision_engine.py core/recipe_manager.py core/config.py database tests/test_decision_engine.py tests/test_recipe_manager.py tests/test_config.py tests/test_database.py
.venv/bin/ruff format --check core/decision_engine.py core/recipe_manager.py core/config.py database tests/test_decision_engine.py tests/test_recipe_manager.py tests/test_config.py tests/test_database.py
```
