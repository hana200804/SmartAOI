"""Edit and validate station configuration."""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.gui import i18n, theme
from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.widgets.data_forms import Fields, validation_text
from app.gui.widgets.data_views import Tasks, text_label
from app.services.app_context import AppContext
from core.config import AppConfig, load_config, save_config
from industrial.camera.video_source import redact_uri

register(
    {
        "settings.general": ("Giao diện và trạm", "Interface and station"),
        "settings.images": ("Lưu trữ ảnh", "Image retention"),
        "settings.camera": ("Camera", "Camera"),
        "settings.plc": ("Thiết lập PLC", "PLC settings"),
        "settings.shifts": ("Ca làm việc", "Shifts"),
        "settings.language": ("Ngôn ngữ", "Language"),
        "settings.vi": ("Tiếng Việt", "Vietnamese"),
        "settings.en": ("Tiếng Anh", "English"),
        "settings.theme": ("Giao diện", "Theme"),
        "settings.timezone": ("Múi giờ nhà máy", "Factory time zone"),
        "settings.timezone_hint": ("Dùng tên múi giờ IANA.", "Use an IANA time zone name."),
        "settings.dark": ("Tối", "Dark"),
        "settings.light": ("Sáng", "Light"),
        "settings.line_name": ("Tên dây chuyền", "Line name"),
        "settings.station_name": ("Tên trạm", "Station name"),
        "settings.save_raw": ("Lưu ảnh gốc", "Save raw images"),
        "settings.all": ("Tất cả", "All"),
        "settings.fail_review": ("Lỗi và xem lại", "Fail and review"),
        "settings.none": ("Không lưu", "None"),
        "settings.save_result": ("Lưu ảnh kết quả", "Save result images"),
        "settings.retention_days": ("Thời gian lưu (ngày)", "Retention (days)"),
        "settings.kind": ("Loại camera", "Camera type"),
        "settings.source": ("Nguồn ảnh", "Image source"),
        "settings.source_hint": ("Để trống để giữ nguồn đã lưu.", "Leave blank to keep the saved source."),
        "settings.fps": ("Khung hình/giây", "Frames per second"),
        "settings.timeout_s": ("Thời gian chờ (giây)", "Timeout (seconds)"),
        "settings.file": ("Tệp ảnh", "Image file"),
        "settings.folder": ("Thư mục ảnh", "Image folder"),
        "settings.video": ("Video", "Video"),
        "settings.webcam": ("Webcam", "Webcam"),
        "settings.rtsp": ("RTSP", "RTSP"),
        "settings.genicam": ("GenICam", "GenICam"),
        "settings.mode": ("Chế độ PLC", "PLC mode"),
        "settings.host": ("Máy chủ", "Host"),
        "settings.port": ("Cổng", "Port"),
        "settings.unit_id": ("Địa chỉ thiết bị", "Unit ID"),
        "settings.poll_ms": ("Chu kỳ đọc (ms)", "Poll interval (ms)"),
        "settings.heartbeat_timeout_ms": ("Chờ nhịp kết nối (ms)", "Heartbeat timeout (ms)"),
        "settings.inspection_timeout_ms": ("Chờ kết quả (ms)", "Inspection timeout (ms)"),
        "settings.allow_real_device": ("Cho phép thiết bị thật", "Allow real device"),
        "settings.real_warning": (
            "Chế độ thiết bị thật có thể gửi lệnh tới PLC vật lý sau khi khởi động lại.",
            "Real mode can send commands to the physical PLC after restart.",
        ),
        "settings.cancel": ("Hủy", "Cancel"),
        "settings.real_confirm": ("Lưu chế độ thiết bị thật", "Save real-device mode"),
        "settings.real_rejected": (
            "Cần chọn Cho phép thiết bị thật (allow_real_device) để lưu chế độ này.",
            "Select Allow real device (allow_real_device) to save real mode.",
        ),
        "settings.code": ("Mã ca", "Shift code"),
        "settings.start": ("Bắt đầu", "Start"),
        "settings.end": ("Kết thúc", "End"),
        "settings.new_shift": ("Thêm ca", "Add shift"),
        "settings.remove_shift": ("Xóa ca", "Remove shift"),
        "settings.shift_rule": (
            "Các ca phải phủ kín ngày, không chồng lặp hoặc trùng mã.",
            "Shifts must cover the local day without gaps, overlaps, or duplicate codes.",
        ),
        "settings.restart": (
            "Ngôn ngữ và giao diện áp dụng khi lưu. Các thiết lập khác áp dụng sau khi khởi động lại.",
            "Language and theme apply when saved. All other settings apply after restart.",
        ),
        "settings.saving": ("Đang lưu cài đặt…", "Saving settings…"),
        "settings.saved": ("Đã lưu cài đặt.", "Settings saved."),
        "settings.audit_error": (
            "Đã lưu tệp cài đặt nhưng không ghi được nhật ký: {error}",
            "Settings file saved, but the audit entry failed: {error}",
        ),
    }
)

_GENERAL = {
    "language": {"vi": "settings.vi", "en": "settings.en"},
    "theme": {"dark": "settings.dark", "light": "settings.light"},
    "timezone": "text",
    "line_name": "text",
    "station_name": "text",
}
_IMAGES = {
    "save_raw": {value: f"settings.{value}" for value in ("all", "fail_review", "none")},
    "save_result": "bool",
    "retention_days": "text",
}
_CAMERA = {
    "kind": {
        **{value: f"settings.{value}" for value in ("file", "folder", "video", "webcam", "rtsp", "genicam")},
        "sim": "data.simulated",
    },
    "source": "optional",
    "fps": "text",
    "timeout_s": "text",
}
_PLC = {
    "mode": {"sim": "data.simulated", "real": "data.real"},
    "host": "text",
    "port": "text",
    "unit_id": "text",
    "poll_ms": "text",
    "heartbeat_timeout_ms": "text",
    "inspection_timeout_ms": "text",
    "allow_real_device": "bool",
}


_NETWORK_CAMERA_KINDS = {"rtsp", "video"}
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _safe_camera_source(source: str) -> str:
    safe = redact_uri(source)
    if "://" in source and safe == source and not _URI_SCHEME.match(source):
        return "—"
    return safe


def _audit_value(key: str, value: Any) -> Any:
    if key == "camera" and isinstance(value["source"], str):
        return {**value, "source": _safe_camera_source(value["source"])}
    return value


class SettingsPage(BasePage):
    nav_key = "nav.settings"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self.saved_config = ctx.config.model_copy(deep=True)
        values = self.saved_config.model_dump(mode="json")
        self.general = Fields("settings", _GENERAL, values)
        self.images = Fields("settings", _IMAGES, values["images"])
        self.camera = Fields("settings", _CAMERA)
        self.plc = Fields("settings", _PLC, values["plc"])
        self.camera_kind = self.camera.inputs["kind"]
        self.camera_source = self.camera.inputs["source"]
        self.plc_mode = self.plc.inputs["mode"]
        self.allow_real_device = self.plc.inputs["allow_real_device"]
        assert isinstance(self.camera_kind, QComboBox)
        assert isinstance(self.camera_source, QLineEdit)
        assert isinstance(self.plc_mode, QComboBox)
        assert isinstance(self.allow_real_device, QCheckBox)
        self._fill_camera(values["camera"])
        self.camera_kind.currentIndexChanged.connect(self._camera_kind_changed)

        outer = QVBoxLayout(self)
        scroll = QScrollArea(widgetResizable=True)
        self.form_body = QWidget()
        scroll.setWidget(self.form_body)
        outer.addWidget(scroll, 1)
        columns = QHBoxLayout(self.form_body)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)
        self.groups = {}
        for name, fields, column in (
            ("general", self.general, left),
            ("images", self.images, left),
            ("camera", self.camera, right),
            ("plc", self.plc, right),
        ):
            group = self.groups[name] = QGroupBox()
            QVBoxLayout(group).addWidget(fields)
            column.addWidget(group)

        self.warning = text_label()
        self.warning.setStyleSheet("color: #f0a020")
        self.groups["plc"].layout().addWidget(self.warning)
        right.addStretch()

        group = self.groups["shifts"] = QGroupBox()
        left.addWidget(group)
        left.addStretch()
        group_layout = QGridLayout(group)
        self.shifts = QTableWidget(0, 3)
        self.shifts.setFixedHeight(135)
        self.shifts.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.shifts.verticalHeader().hide()
        self.shifts.verticalHeader().setDefaultSectionSize(27)
        group_layout.addWidget(self.shifts, 0, 0, 1, 2)
        self.add_shift, self.remove_shift = QPushButton(), QPushButton()
        group_layout.addWidget(self.add_shift, 1, 0)
        group_layout.addWidget(self.remove_shift, 1, 1)
        for shift in values["shifts"]:
            self._insert_shift(shift)
        self.add_shift.clicked.connect(lambda: self._insert_shift({}))
        self.remove_shift.clicked.connect(self._remove_shift)

        footer = QHBoxLayout()
        self.note, self.status, self.save_button = text_label(), text_label(), QPushButton()
        outer.addWidget(self.status)
        footer.addWidget(self.note, 1)
        footer.addWidget(self.save_button)
        outer.addLayout(footer)

        self.tasks = Tasks(self, self._error)
        self.plc_mode.currentIndexChanged.connect(self._render_warning)
        self.save_button.clicked.connect(self.save)
        self.retranslate()

    def _insert_shift(self, values: dict[str, str]) -> None:
        row = self.shifts.rowCount()
        self.shifts.insertRow(row)
        for column, key in enumerate(("code", "start", "end")):
            value = values.get(key, "")
            self.shifts.setItem(
                row,
                column,
                QTableWidgetItem(value.removesuffix(":00") if key != "code" and len(value) == 8 else value),
            )
        self.shifts.setCurrentCell(row, 0)

    def _remove_shift(self) -> None:
        if self.shifts.currentRow() >= 0:
            self.shifts.removeRow(self.shifts.currentRow())

    def retranslate(self) -> None:
        for fields in (self.general, self.images, self.camera, self.plc):
            fields.retranslate()
        for name, group in self.groups.items():
            group.setTitle(tr(f"settings.{name}"))
        self.shifts.setHorizontalHeaderLabels([tr(f"settings.{key}") for key in ("code", "start", "end")])
        self.add_shift.setText(tr("settings.new_shift"))
        self.remove_shift.setText(tr("settings.remove_shift"))
        self.note.setText(tr("settings.restart"))
        self.save_button.setText(tr("data.save"))
        self.general.inputs["timezone"].setToolTip(tr("settings.timezone_hint"))
        self.camera_source.setToolTip(tr("settings.source_hint"))
        self._render_warning()

    def _fill_camera(self, values: dict[str, Any]) -> None:
        self.camera.fill({key: value for key, value in values.items() if key != "source"})
        self._camera_kind_changed()
        source = values["source"]
        safe_source = _safe_camera_source(str(source)) if source is not None else ""
        self.camera_source.setPlaceholderText(safe_source)

    def _camera_kind_changed(self) -> None:
        self.camera_source.clear()
        echo = (
            QLineEdit.EchoMode.Password
            if self.camera_kind.currentData() in _NETWORK_CAMERA_KINDS
            else QLineEdit.EchoMode.Normal
        )
        self.camera_source.setEchoMode(echo)

    def _render_warning(self) -> None:
        real = self.plc_mode.currentData() == "real"
        self.allow_real_device.setEnabled(real)
        self.warning.setText(tr("settings.real_warning"))
        self.warning.setVisible(real)

    def _input_config(self) -> AppConfig:
        data = self.saved_config.model_dump(mode="json")
        camera = self.camera.values()
        if camera["source"] is None:
            camera["source"] = self.saved_config.camera.source
        elif camera["kind"] == "webcam" and camera["source"].isdecimal():
            camera["source"] = int(camera["source"])
        shifts = [
            {
                key: self.shifts.item(row, col).text().strip()
                for col, key in enumerate(("code", "start", "end"))
            }
            for row in range(self.shifts.rowCount())
        ]
        data.update(
            **self.general.values(),
            camera=camera,
            images=self.images.values(),
            plc=self.plc.values(),
            shifts=shifts,
        )
        return AppConfig.model_validate(data)

    def save(self) -> None:
        if self.tasks.active("save"):
            return
        try:
            candidate = self._input_config()
        except ValidationError as error:
            labels = {
                name: f"settings.{name}"
                for name in (
                    *_GENERAL,
                    *_CAMERA,
                    *_IMAGES,
                    *_PLC,
                    "camera",
                    "images",
                    "plc",
                    "shifts",
                    "code",
                    "start",
                    "end",
                )
            }
            messages = {
                "PLC mode 'real' requires allow_real_device: true": "settings.real_rejected",
                "Shifts must cover the local day without gaps, overlaps, or duplicate codes": "settings.shift_rule",
                "Use a valid IANA time zone": "settings.timezone_hint",
            }
            self.status.setText(validation_text(error, labels, messages))
            return
        previous = self.saved_config
        if candidate.plc.mode == "real" and previous.plc.mode != "real" and not self._confirm_real():
            return

        old = previous.model_dump(mode="json")
        new = candidate.model_dump(mode="json")
        path, repo, operator = self.ctx.config_path, self.ctx.repository, self.ctx.operator
        self.form_body.setEnabled(False)
        self.save_button.setEnabled(False)
        self.status.setText(tr("settings.saving"))

        def persist() -> tuple[AppConfig, str | None]:
            latest = load_config(path) if path.is_file() else previous
            before = latest.model_dump(mode="json")
            # Merge edited fields into the latest file so changes from the camera page survive.
            data = {**before}
            for key, value in new.items():
                if value == old[key]:
                    continue
                if isinstance(value, dict):
                    edits = {field: item for field, item in value.items() if item != old[key][field]}
                    data[key] = {**before[key], **edits}
                else:
                    data[key] = value
            merged = AppConfig.model_validate(data)
            after = merged.model_dump(mode="json")
            diff = {
                key: {"old": _audit_value(key, before[key]), "new": _audit_value(key, value)}
                for key, value in after.items()
                if before[key] != value
            }
            save_config(merged, path)
            try:
                repo.audit(operator, "save", "settings", path.name, {"diff": diff})
            except Exception as error:
                return merged, type(error).__name__
            return merged, None

        self.tasks.run("save", persist, lambda result: self._saved(*result))

    def _confirm_real(self) -> bool:
        dialog = QMessageBox(
            QMessageBox.Icon.Warning,
            tr("settings.real_confirm"),
            tr("settings.real_warning"),
            parent=self,
        )
        accept = dialog.addButton(tr("settings.real_confirm"), QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton(tr("settings.cancel"), QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        confirmed = dialog.clickedButton() == accept
        dialog.deleteLater()
        return confirmed

    def _saved(self, config: AppConfig, audit_error: str | None) -> None:
        self.saved_config = config
        values = config.model_dump(mode="json")
        for form, section in (
            (self.general, values),
            (self.images, values["images"]),
            (self.plc, values["plc"]),
        ):
            form.fill(section)
        self._fill_camera(values["camera"])
        self.shifts.setRowCount(0)
        for shift in values["shifts"]:
            self._insert_shift(shift)
        self.ctx.config.language = config.language
        self.ctx.config.theme = config.theme
        i18n.set_language(config.language)
        self.retranslate()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            theme.apply_theme(app, config.theme)
        self.form_body.setEnabled(True)
        self.save_button.setEnabled(True)
        self.status.setText(
            tr("settings.audit_error", error=audit_error) if audit_error else tr("settings.saved")
        )

    def _error(self, error: Exception) -> None:
        self.status.setText(tr("data.error", detail=type(error).__name__))
        enabled = not self.tasks.active("save")
        self.form_body.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
