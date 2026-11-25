"""Configure the camera and verify acquisition without blocking the HMI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.cli import LINES
from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.widgets.image_viewer import ImageViewer
from app.gui.widgets.ops_common import BackgroundTask, state_text
from app.services.app_context import AppContext
from core.config import CameraConfig, save_config
from core.models import Frame
from industrial.camera.base import CameraInfo, CameraState
from industrial.camera.factory import create_source
from industrial.camera.sim_source import items_from_folder
from industrial.camera.video_source import redact_uri

register(
    {
        "camera.active": ("Nguồn đang sử dụng", "Active source"),
        "camera.configured": ("Nguồn đã cấu hình", "Configured source"),
        "camera.edit": ("Cấu hình nguồn camera", "Camera source settings"),
        "camera.kind": ("Loại nguồn", "Source type"),
        "camera.source": ("Đường dẫn / địa chỉ", "Path / address"),
        "camera.timeout": ("Thời gian chờ (s)", "Timeout (s)"),
        "camera.test": ("Thử nguồn", "Test source"),
        "camera.save": ("Lưu cấu hình", "Save settings"),
        "camera.saved": ("Đã lưu cấu hình và ghi nhật ký thay đổi.", "Settings saved and audited."),
        "camera.audit_failed": (
            "Đã lưu cấu hình. Ghi nhật ký thay đổi thất bại.",
            "Settings saved. Audit write failed.",
        ),
        "camera.test_ok": (
            "Đã nhận ảnh · thời gian grab {ms:.1f} ms",
            "Frame acquired · grab latency {ms:.1f} ms",
        ),
        "camera.test_failed": ("Thử nguồn thất bại · {detail}", "Source test failed · {detail}"),
        "camera.no_frame": ("Nguồn đã mở nhưng không có ảnh.", "The source opened without a frame."),
        "camera.source_required": (
            "Hãy nhập đường dẫn, chỉ số webcam hoặc URI phù hợp.",
            "Enter a path, webcam index, or suitable URI.",
        ),
        "camera.secret": (
            "Địa chỉ mạng nhập vào được ẩn. Để trống để giữ địa chỉ đã lưu.",
            "Network address entry is hidden. Leave blank to keep the saved address.",
        ),
        "camera.sim_hint": (
            "Manifest demo hoặc thư mục ảnh. Để trống để dùng DeepPCB.",
            "Demo manifest or image folder. Leave blank to use DeepPCB.",
        ),
        "camera.changed": (
            "Cấu hình mới áp dụng cho lần thử nguồn tiếp theo.",
            "Settings apply to the next source test.",
        ),
        "camera.real": ("Thiết bị / luồng thật", "Live device / stream"),
        "camera.help_title": ("Chiếu sáng, ống kính và trigger", "Lighting, lens, and trigger"),
        "camera.help": (
            "Cố định khoảng cách làm việc và chọn trường nhìn đủ phủ vùng kiểm tra. Khóa phơi sáng và gain sau khi lấy ảnh mẫu. Đồng bộ cảm biến vị trí với camera và đèn strobe, rồi kiểm tra độ nhòe ở tốc độ vận hành.",
            "Fix the working distance and choose a field of view that covers the inspection area. Lock exposure and gain after sampling. Synchronize the position sensor with the camera and strobe, then check blur at operating speed.",
        ),
        "camera.kind.file": ("Một tệp ảnh", "Single image"),
        "camera.kind.folder": ("Thư mục ảnh", "Image folder"),
        "camera.kind.video": ("Tệp video", "Video file"),
        "camera.kind.webcam": ("Webcam", "Webcam"),
        "camera.kind.rtsp": ("Luồng mạng", "Network stream"),
        "camera.kind.sim": ("Mô phỏng", "Simulation"),
        "camera.kind.genicam": ("GenICam", "GenICam"),
    }
)

KINDS = ("file", "folder", "video", "webcam", "rtsp", "sim")


def _display_source(value: str | int | None) -> str:
    return redact_uri(str(value)) if value is not None else "—"


def _first_frame(config: CameraConfig, root: Path) -> tuple[Frame | None, CameraInfo, float]:
    value = config.source
    if config.kind in {"file", "folder", "video"} and isinstance(value, str) and "://" not in value:
        value = str(root / value)
    if config.kind == "sim":
        from scripts.build_demo_assets import load_manifest

        path = root / str(value) if value else LINES["deeppcb"][1]
        items = items_from_folder(path) if path.is_dir() else load_manifest(path)
        source = create_source("sim", items=items)
    elif config.kind in {"file", "folder"}:
        option = "path" if config.kind == "file" else "dir"
        source = create_source(config.kind, **{option: value})
    else:
        kwargs = {"open_timeout_s": config.timeout_s}
        source = create_source(config.kind, uri=value, **kwargs)
    with source:
        start = time.perf_counter()
        frame = source.grab(config.timeout_s)
        latency = (time.perf_counter() - start) * 1000
        return frame, source.info, latency


class CameraPage(BasePage):
    nav_key = "nav.camera"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self._loaded = ctx.config.camera
        self._snapshot: dict[str, Any] = {}
        self._tested_info: CameraInfo | None = None
        self._status: tuple[str, dict] = ("ops.empty", {})
        self._test = BackgroundTask(self, self._test_finished)
        self._save = BackgroundTask(self, self._save_finished)

        root = QVBoxLayout(self)
        content = QHBoxLayout()
        root.addLayout(content, 1)
        panel = QVBoxLayout()
        content.addLayout(panel, 2)
        self.info_group = QGroupBox()
        info_layout = QVBoxLayout(self.info_group)
        self.info = QLabel(wordWrap=True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        info_layout.addWidget(self.info)
        panel.addWidget(self.info_group)

        self.edit_group = QGroupBox()
        form = QFormLayout(self.edit_group)
        self.kind_label, self.source_label, self.timeout_label = QLabel(), QLabel(), QLabel()
        self.kind = QComboBox()
        for kind in (*KINDS, "genicam"):
            self.kind.addItem(kind, kind)
        self.kind.model().item(self.kind.count() - 1).setEnabled(False)
        self.kind.setCurrentIndex(self.kind.findData(self._loaded.kind))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.source = QLineEdit()
        self.fps = QDoubleSpinBox(minimum=0.01, maximum=1000.0, value=self._loaded.fps, decimals=2)
        self.timeout = QDoubleSpinBox(minimum=0.01, maximum=600.0, value=self._loaded.timeout_s, decimals=2)
        form.addRow(self.kind_label, self.kind)
        form.addRow(self.source_label, self.source)
        form.addRow("FPS", self.fps)
        form.addRow(self.timeout_label, self.timeout)
        self.source_hint = QLabel(wordWrap=True)
        self.source_hint.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.source_hint)
        buttons = QHBoxLayout()
        self.test_button, self.save_button = QPushButton(), QPushButton()
        self.test_button.clicked.connect(self._test_source)
        self.save_button.clicked.connect(self._save_source)
        buttons.addWidget(self.test_button)
        buttons.addWidget(self.save_button)
        form.addRow(buttons)
        panel.addWidget(self.edit_group)

        self.help_title, self.help = QLabel(), QLabel(wordWrap=True)
        self.help_title.setStyleSheet("font-weight:600")
        panel.addWidget(self.help_title)
        panel.addWidget(self.help)
        panel.addStretch()
        preview = QVBoxLayout()
        content.addLayout(preview, 4)
        self.status = QLabel(wordWrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        preview.addWidget(self.status)
        self.viewer = ImageViewer()
        self.viewer.setMinimumSize(300, 250)
        preview.addWidget(self.viewer, 1)
        self._kind_changed()
        self.retranslate()
        bridge.stats_updated.connect(self._refresh)

    def on_show(self) -> None:
        if self._loaded != self.ctx.config.camera and not self._save.running:
            self._loaded = self.ctx.config.camera
            self.kind.setCurrentIndex(self.kind.findData(self._loaded.kind))
            self.fps.setValue(self._loaded.fps)
            self.timeout.setValue(self._loaded.timeout_s)
            self._kind_changed()
        self._refresh(self.bridge.snapshot())

    def retranslate(self) -> None:
        self.edit_group.setTitle(tr("camera.edit"))
        self.kind_label.setText(tr("camera.kind"))
        self.source_label.setText(tr("camera.source"))
        self.timeout_label.setText(tr("camera.timeout"))
        self.test_button.setText(tr("camera.test"))
        self.save_button.setText(tr("camera.save"))
        self.help_title.setText(tr("camera.help_title"))
        self.help.setText(tr("camera.help"))
        for index in range(self.kind.count()):
            self.kind.setItemText(index, tr(f"camera.kind.{self.kind.itemData(index)}"))
        self._update_source_hint()
        self._message(self._status[0], **self._status[1])
        self._draw_info()

    def _kind_changed(self) -> None:
        kind = self.kind.currentData()
        saved = self._loaded.source if self._loaded.kind == kind else None
        self.source.clear()
        self.source.setEchoMode(QLineEdit.EchoMode.Password if kind == "rtsp" else QLineEdit.EchoMode.Normal)
        if saved is not None and kind != "rtsp":
            self.source.setText(_display_source(saved))
        self._update_source_hint()
        self._controls()

    def _update_source_hint(self) -> None:
        kind = self.kind.currentData()
        saved = self._loaded.source if self._loaded.kind == kind else None
        self.source.setPlaceholderText(_display_source(saved) if kind == "rtsp" and saved else "")
        hint = "camera.secret" if kind == "rtsp" else "camera.sim_hint" if kind == "sim" else ""
        self.source_hint.setText(tr(hint) if hint else "")
        self.source_hint.setVisible(bool(hint))

    def _controls(self) -> None:
        allowed = self.kind.currentData() in KINDS and not self._save.running and not self._test.running
        self.test_button.setEnabled(allowed)
        self.save_button.setEnabled(allowed)
        for field in (self.kind, self.source, self.fps, self.timeout):
            field.setEnabled(not self._save.running and not self._test.running)

    def _camera_config(self) -> CameraConfig | None:
        kind = self.kind.currentData()
        value = self.source.text().strip()
        if not value and kind == "rtsp" and self._loaded.kind == kind:
            value = self._loaded.source
        if (not value and kind != "sim") or (kind == "webcam" and not str(value).isdecimal()):
            self._message("camera.source_required")
            return None
        if value and kind not in {"rtsp", "video"} and "://" in str(value):
            self._message("camera.source_required")
            return None
        return CameraConfig(
            kind=kind, source=value or None, fps=self.fps.value(), timeout_s=self.timeout.value()
        )

    def _test_source(self) -> None:
        config = self._camera_config()
        if config is not None and self._test.start(lambda: _first_frame(config, self.ctx.root)):
            self._message("ops.working")
            self._controls()

    def _test_finished(
        self, value: tuple[Frame | None, CameraInfo, float] | None, error: Exception | None
    ) -> None:
        self._controls()
        if error:
            self._tested_info = None
            self.viewer.set_image(None)
            # Only the exception type crosses into the HMI for arbitrary adapter/config errors.
            detail = (
                tr("camera.source_required")
                if isinstance(error, (ValueError, TypeError))
                else type(error).__name__
            )
            self._message("camera.test_failed", detail=detail)
        else:
            frame, self._tested_info, ms = value
            self.viewer.set_image(frame.image if frame is not None else None)
            self._message("camera.test_ok", ms=ms) if frame is not None else self._message("camera.no_frame")
        self._draw_info()

    def _save_source(self) -> None:
        config = self._camera_config()
        if config is None:
            return
        snapshot = self.ctx.config.model_copy(update={"camera": config}, deep=True)

        def save() -> tuple[CameraConfig, bool]:
            save_config(snapshot, self.ctx.config_path)
            try:
                self.ctx.repository.audit(
                    self.ctx.operator,
                    "camera_config_saved",
                    "config",
                    "camera",
                    {
                        "kind": config.kind,
                        "source": _display_source(config.source),
                        "fps": config.fps,
                        "timeout_s": config.timeout_s,
                    },
                )
            except Exception:
                return config, False
            return config, True

        if self._save.start(save):
            self._message("ops.working")
            self._controls()

    def _save_finished(self, value: tuple[CameraConfig, bool] | None, error: Exception | None) -> None:
        if error:
            self._message("ops.error", detail=type(error).__name__)
        else:
            config, audited = value
            self.ctx.config.camera = self._loaded = config
            self._kind_changed()
            self._message("camera.saved" if audited else "camera.audit_failed")
        self._controls()
        self._draw_info()

    def _message(self, key: str, **fmt: object) -> None:
        self._status = key, fmt
        self.status.setText(tr(key, **fmt))

    def _refresh(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = snapshot
        self._draw_info()

    def _draw_info(self) -> None:
        running = self.bridge.runner
        line = self._snapshot.get("line") or {}
        info = running.source.info if running is not None else self._tested_info
        self.info_group.setTitle(tr("camera.active" if running is not None else "camera.configured"))
        if info is not None:
            size = f"{info.width} × {info.height}" if info.width and info.height else ""
            fps = f"{info.fps:.1f} FPS" if info.fps else ""
            label = tr("app.simulated" if info.simulated else "camera.real")
            source = f"{tr(f'camera.kind.{info.kind}')} · {label}\n{_display_source(info.source_id)}"
            state = line.get("camera_state") if running is not None else CameraState.CLOSED.value
            self.info.setText(f"{source}\n" + " · ".join(filter(None, (state_text(state), size, fps))))
        else:
            self.info.setText(
                f"{tr(f'camera.kind.{self._loaded.kind}')}\n{_display_source(self._loaded.source)}"
            )
