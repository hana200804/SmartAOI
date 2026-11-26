"""Live HMI with coalesced preview updates and a recent result strip."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Slot
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.cli import LINES
from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.image_viewer import ImageViewer, ndarray_to_qimage
from app.gui.widgets.ops_common import BackgroundTask, state_text
from app.services.annotate import heatmap_overlay
from app.services.app_context import AppContext
from core.models import InspectionResult
from industrial.camera.file_source import FileSource

register(
    {
        "live.line": ("Dây chuyền mô phỏng", "Simulated line"),
        "live.cycle": ("Chu kỳ (s)", "Cycle (s)"),
        "live.faults": ("Xác suất lỗi (%)", "Fault probability (%)"),
        "live.boxes": ("Hộp lỗi", "Boxes"),
        "live.heat": ("Bản đồ nhiệt", "Heatmap"),
        "live.fit": ("Vừa khung", "Fit"),
        "live.open": ("Mở ảnh…", "Open image…"),
        "live.fov": ("Mặc định theo tên ảnh", "Defaults to file stem"),
        "live.units": ("Sản phẩm", "Units"),
        "live.latency": ("Độ trễ P95 (ms)", "P95 latency (ms)"),
        "live.queue": ("Hàng đợi", "Queue"),
        "live.recent": ("Kết quả gần đây", "Recent results"),
        "live.latest": ("Về ảnh mới nhất", "Back to latest"),
        "live.part": ("Mã sản phẩm", "Part ID"),
        "live.reasons": ("Lý do", "Reasons"),
        "live.no_defects": ("Không phát hiện lỗi", "No defects detected"),
        "live.queue_full": ("Chưa nhận ảnh. Hàng đợi đang bận.", "Image not accepted. The queue is busy."),
        "live.real_mode": (
            "Chuyển PLC sang chế độ mô phỏng để chạy dữ liệu mẫu.",
            "Set PLC mode to simulation to run demo data.",
        ),
    }
)

Preview = tuple[InspectionResult, np.ndarray | None]


class LivePage(BasePage):
    nav_key = "nav.live"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self._state = "RUNNING" if bridge.runner is not None else "STOPPED"
        self._loading_recipe = False
        self._pending: Preview | None = None
        self._displayed: Preview | None = None
        self._recent: deque[tuple[Preview, QIcon]] = deque(maxlen=12)
        self._selected: str | None = None
        self._default_fov = ""
        self._manual_path: Path | None = None
        self._manual = BackgroundTask(self, self._manual_loaded)
        self._timer = QTimer(self, interval=100)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._display_latest)
        self._timer.start()

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        root.addLayout(controls)
        self.line_label, self.cycle_label, self.faults_label = QLabel(), QLabel(), QLabel()
        self.line = QComboBox()
        for line in LINES:
            self.line.addItem(line, line)
        self.line.currentIndexChanged.connect(self._update_controls)
        self.cycle = QDoubleSpinBox(minimum=0.02, maximum=60, value=1.0, singleStep=0.1, decimals=2)
        self.faults = QDoubleSpinBox(minimum=0, maximum=100, decimals=1)
        self.start_button, self.stop_button = QPushButton(), QPushButton()
        self.start_button.clicked.connect(self._start_line)
        self.stop_button.clicked.connect(self._stop_line)
        self.line_status = QLabel()
        for widget in (
            self.line_label,
            self.line,
            self.cycle_label,
            self.cycle,
            self.faults_label,
            self.faults,
            self.start_button,
            self.stop_button,
            self.line_status,
        ):
            controls.addWidget(widget)
        controls.addStretch()
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback.hide()
        root.addWidget(self.feedback)

        cards = QHBoxLayout()
        self.metrics: dict[str, tuple[QLabel, QLabel]] = {}
        for key in ("units", "PASS", "FAIL", "REVIEW", "latency", "queue"):
            card = QFrame(objectName="liveMetric")
            card.setStyleSheet("QFrame#liveMetric {border:1px solid palette(mid); border-radius:4px}")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(10, 5, 10, 5)
            heading = QLabel(objectName="kpiTitle")
            value = QLabel("—", objectName="kpiValue")
            if key in VERDICT_HEX:
                value.setStyleSheet(f"color:{VERDICT_HEX[key]}")
            self.metrics[key] = heading, value
            layout.addWidget(heading)
            layout.addWidget(value)
            cards.addWidget(card, 1)
        root.addLayout(cards)

        content = QHBoxLayout()
        root.addLayout(content, 1)
        preview = QVBoxLayout()
        content.addLayout(preview, 5)
        tools = QHBoxLayout()
        self.boxes, self.heat = QCheckBox(checked=True), QCheckBox()
        self.fit_button = QPushButton()
        self.open_button = QPushButton()
        self.fov = QLineEdit()
        self.fov.setMaximumWidth(190)
        self.fov_label = QLabel("FOV")
        for widget in (self.boxes, self.heat, self.fit_button):
            tools.addWidget(widget)
        tools.addStretch()
        for widget in (self.fov_label, self.fov, self.open_button):
            tools.addWidget(widget)
        preview.addLayout(tools)
        self.viewer = ImageViewer()
        self.viewer.setMinimumSize(320, 240)
        preview.addWidget(self.viewer, 1)
        self.boxes.toggled.connect(self.viewer.show_boxes)
        self.heat.toggled.connect(self._toggle_heat)
        self.fit_button.clicked.connect(self.viewer.fit)
        self.open_button.clicked.connect(self._choose_image)

        detail = QVBoxLayout()
        content.addLayout(detail, 2)
        self.verdict = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.verdict.setMinimumHeight(62)
        detail.addWidget(self.verdict)
        self.origin = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        detail.addWidget(self.origin)
        fields = QGridLayout()
        self.detail_fields: dict[str, tuple[QLabel, QLabel]] = {}
        for row, key in enumerate(("part", "serial", "time")):
            label, value = QLabel(), QLabel("—")
            value.setTextFormat(Qt.TextFormat.PlainText)
            fields.addWidget(label, row, 0)
            fields.addWidget(value, row, 1)
            self.detail_fields[key] = label, value
        detail.addLayout(fields)
        self.reasons_heading = QLabel()
        self.reasons = QPlainTextEdit(readOnly=True)
        self.reasons.setMaximumHeight(118)
        self.reasons.setMinimumHeight(82)
        detail.addWidget(self.reasons_heading)
        detail.addWidget(self.reasons)
        self.defects_heading = QLabel()
        self.defects = QListWidget()
        detail.addWidget(self.defects_heading)
        detail.addWidget(self.defects, 1)

        strip = QHBoxLayout()
        self.recent_heading = QLabel()
        strip.addWidget(self.recent_heading)
        strip.addStretch()
        self.latest_button = QPushButton()
        self.latest_button.clicked.connect(self._follow_latest)
        strip.addWidget(self.latest_button)
        root.addLayout(strip)
        thumbs = QHBoxLayout()
        self.thumbnails: list[QPushButton] = []
        for index in range(12):
            button = QPushButton()
            button.setIconSize(QSize(68, 37))
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setFixedSize(80, 48)
            button.clicked.connect(lambda checked=False, i=index: self._select_recent(i))
            self.thumbnails.append(button)
            thumbs.addWidget(button)
        thumbs.addStretch(1)
        root.addLayout(thumbs)

        bridge.result_ready.connect(self._receive_result)
        bridge.stats_updated.connect(self._receive_stats)
        bridge.line_state_changed.connect(self._line_state)
        bridge.busy_changed.connect(self._recipe_busy)
        self.retranslate()
        self._receive_stats(bridge.snapshot())

    def on_show(self) -> None:
        self._update_controls()
        self._display_latest()
        QTimer.singleShot(0, self.viewer.fit)

    def retranslate(self) -> None:
        for widget, key in (
            (self.line_label, "live.line"),
            (self.cycle_label, "live.cycle"),
            (self.faults_label, "live.faults"),
            (self.start_button, "ops.start"),
            (self.stop_button, "ops.stop"),
            (self.boxes, "live.boxes"),
            (self.heat, "live.heat"),
            (self.fit_button, "live.fit"),
            (self.open_button, "live.open"),
            (self.reasons_heading, "live.reasons"),
            (self.defects_heading, "ops.defects"),
            (self.recent_heading, "live.recent"),
            (self.latest_button, "live.latest"),
        ):
            widget.setText(tr(key))
        self.fov.setPlaceholderText(tr("live.fov"))
        self.fov.setAccessibleName("FOV")
        for key, (label, _) in self.metrics.items():
            label.setText(tr(f"verdict.{key}" if key in VERDICT_HEX else f"live.{key}"))
        for key, (label, _) in self.detail_fields.items():
            label.setText("Serial" if key == "serial" else tr("ops.time" if key == "time" else "live.part"))
        for index, line in enumerate(LINES):
            self.line.setItemText(index, tr(f"ops.line_{line}"))
        self._update_controls()
        self._result_text(self._displayed[0] if self._displayed else None)
        self._render_strip()

    def _update_controls(self) -> None:
        model = self.line.model()
        for index in range(self.line.count()):
            line = self.line.itemData(index)
            available = LINES[line][1].is_file()
            model.item(index).setEnabled(available)
            self.line.setItemData(
                index, "" if available else tr("ops.demo_missing"), Qt.ItemDataRole.ToolTipRole
            )
        line = self.line.currentData()
        if line is None or not LINES[line][1].is_file():
            available_index = next((i for i in range(self.line.count()) if model.item(i).isEnabled()), -1)
            if self.line.currentIndex() != available_index:
                self.line.setCurrentIndex(available_index)
            line = self.line.currentData()
        active = self._state in {"STARTING", "RUNNING", "STOPPING"}
        unlocked = not active and not self._loading_recipe and not self.bridge.property("ops_batch_active")
        sim = self.ctx.config.plc.mode == "sim"
        self.start_button.setEnabled(bool(line) and unlocked and sim)
        self.start_button.setToolTip(
            tr("live.real_mode") if not sim else tr("ops.demo_missing") if not line else ""
        )
        self.stop_button.setEnabled(self._state == "RUNNING")
        for control in (self.line, self.cycle, self.faults):
            control.setEnabled(not active)
        self.open_button.setEnabled(
            not self._manual.running
            and not self._loading_recipe
            and not self.bridge.property("ops_batch_active")
            and self._state not in {"STARTING", "STOPPING"}
        )
        self.line_status.setText(state_text(self._state.split(":", 1)[0]))

    def _start_line(self) -> None:
        if self.start_button.isEnabled():
            self.feedback.hide()
            self.bridge.start_line(
                self.line.currentData(), cycle_time_s=self.cycle.value(), faults=self.faults.value() / 100
            )

    def _stop_line(self) -> None:
        if self.stop_button.isEnabled():
            self._line_state("STOPPING")
            self.bridge.stop_line()

    @Slot(str)
    def _line_state(self, state: str) -> None:
        self._state = state
        if state.startswith("ERROR:"):
            self._message("ops.error", detail=state.partition(":")[2].strip())
        self._update_controls()

    @Slot(bool)
    def _recipe_busy(self, busy: bool) -> None:
        self._loading_recipe = busy
        self._update_controls()

    def _receive_stats(self, snapshot: dict[str, Any]) -> None:
        line = snapshot.get("line") or {}
        service = snapshot.get("service") or {}
        plc = line.get("plc") or {}
        bins = service.get("by_verdict") or {}
        values = {
            "units": line.get("units", service.get("processed")),
            "PASS": plc.get("pass", bins.get("PASS", 0) if service else None),
            "FAIL": plc.get("fail", bins.get("FAIL", 0) if service else None),
            "REVIEW": plc.get("review", bins.get("REVIEW", 0) if service else None),
            "latency": service.get("latency_ms_p95"),
            "queue": service.get("queue_size"),
        }
        for key, value in values.items():
            self.metrics[key][1].setText(
                "—" if value is None else f"{value:.1f}" if key == "latency" else str(value)
            )
        self._update_controls()

    @Slot(object, object)
    def _receive_result(self, result: InspectionResult, image: np.ndarray | None) -> None:
        icon = QIcon()
        if image is not None and image.size:
            h, w = image.shape[:2]
            scale = min(68 / w, 37 / h, 1)
            thumb = cv2.resize(
                image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
            )
            icon = QIcon(QPixmap.fromImage(ndarray_to_qimage(thumb)))
        self._pending = result, image
        self._recent.appendleft(((result, image), icon))
        if self.isVisible():
            self._render_strip()

    def _display_latest(self) -> None:
        if self.isVisible() and self._selected is None and self._pending is not None:
            preview, self._pending = self._pending, None
            self._display(preview)
            self._render_strip()

    def _display(self, preview: Preview) -> None:
        self._displayed = preview
        result, _ = preview
        self.viewer.set_defects(result.defects)
        self._render_preview()
        self._result_text(result)

    def _toggle_heat(self, enabled: bool) -> None:
        self._render_preview(keep_view=True)

    def _render_preview(self, *, keep_view: bool = False) -> None:
        if self._displayed:
            result, image = self._displayed
            heat = next(
                (
                    o.anomaly_map
                    for name in ("anomaly", "golden")
                    for o in result.outputs
                    if o.inspector == name and o.anomaly_map is not None
                ),
                None,
            )
            self.heat.setEnabled(heat is not None and image is not None)
            if heat is not None and image is not None and self.heat.isChecked():
                image = heatmap_overlay(image, heat)
            self.viewer.set_image(image, keep_view=keep_view)

    def _result_text(self, result: InspectionResult | None) -> None:
        if result is None:
            self.verdict.setText(tr("ops.empty"))
            self.verdict.setStyleSheet("font-size:18px; font-weight:600")
            self.heat.setEnabled(False)
            return
        verdict = result.verdict.value
        self.verdict.setText(tr(f"verdict.{verdict}"))
        self.verdict.setStyleSheet(
            f"border:2px solid {VERDICT_HEX[verdict]}; color:{VERDICT_HEX[verdict]}; "
            "border-radius:5px; font-size:32px; font-weight:700"
        )
        self.origin.setText(tr("app.simulated") if result.context.simulated else "")
        info = {
            "part": result.context.part_id,
            "serial": result.context.serial_number,
            "time": f"{result.total_ms:.1f}",
        }
        for key, value in info.items():
            self.detail_fields[key][1].setText("—" if value is None else str(value))
        self.reasons.setPlainText("\n".join(result.reasons) or "—")
        self.defects.clear()
        self.defects.addItems(
            [f"{d.defect_type}  ·  {d.confidence:.0%}  ·  {d.source.value}" for d in result.defects]
            or [tr("live.no_defects")]
        )

    def _render_strip(self) -> None:
        self.latest_button.setEnabled(self._selected is not None)
        for index, button in enumerate(self.thumbnails):
            if index >= len(self._recent):
                button.hide()
                continue
            (result, _), icon = self._recent[index]
            key = result.verdict.value
            heading = (
                str(result.context.part_id) if result.context.part_id is not None else tr(f"verdict.{key}")
            )
            tooltip = f"{heading} · {tr(f'verdict.{key}')}"
            button.setIcon(icon)
            button.setText(heading if icon.isNull() else "")
            button.setToolTip(tooltip)
            button.setAccessibleName(tooltip)
            width = 3 if self._selected == result.inspection_id else 2
            button.setStyleSheet(f"border:{width}px solid {VERDICT_HEX[key]}; padding:2px")
            button.show()

    def _select_recent(self, index: int) -> None:
        preview, _ = self._recent[index]
        self._selected = preview[0].inspection_id
        self._display(preview)
        self._render_strip()

    def _follow_latest(self) -> None:
        self._selected = None
        if self._recent:
            self._pending = self._recent[0][0]
        self._render_strip()

    def _message(self, key: str, **fmt: object) -> None:
        self.feedback.setText(tr(key, **fmt))
        self.feedback.show()

    def _choose_image(self) -> None:
        if self.ctx.recipe is None:
            self._message("ops.no_recipe")
            return
        name, _ = QFileDialog.getOpenFileName(self, tr("live.open"), filter=tr("ops.image_filter"))
        if not name:
            return
        path = self._manual_path = Path(name)
        default = path.stem.removesuffix("_test")
        if not self.fov.text().strip() or self.fov.text() == self._default_fov:
            self.fov.setText(default)
        self._default_fov = default
        self._manual.start(lambda: self._read(path))
        self._message("ops.working")
        self._update_controls()

    @staticmethod
    def _read(path: Path) -> np.ndarray:
        with FileSource(path) as source:
            frame = source.grab()
            assert frame is not None
            return frame.image

    def _manual_loaded(self, image: np.ndarray | None, error: Exception | None) -> None:
        self._update_controls()
        if error:
            self._message("ops.error", detail=str(error))
        elif (
            self._loading_recipe
            or self.bridge.property("ops_batch_active")
            or self._state in {"STARTING", "STOPPING"}
        ):
            self._message("ops.station_locked")
        else:
            context = self.ctx.make_context(fov_id=self.fov.text().strip() or self._default_fov)
            if self.bridge.inspect_image(image, context, str(self._manual_path)) is None:
                self._message("live.queue_full")
            else:
                self.feedback.hide()
                self._follow_latest()
