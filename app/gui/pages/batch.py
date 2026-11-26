"""Inspect a folder or demo manifest through the shared inspection service."""

from __future__ import annotations

import csv
from collections import Counter
from contextlib import suppress
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.cli import LINES
from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.ops_common import BackgroundTask, make_table, mark_verdict, put_row
from app.services.app_context import AppContext
from app.services.inspection_service import QueueFullError
from core.errors import CameraError, ImageInvalidError
from core.models import Verdict
from core.recipe import Recipe
from industrial.camera.file_source import FileSource
from industrial.camera.sim_source import SimItem

register(
    {
        "batch.source": ("Nguồn ảnh", "Image source"),
        "batch.folder": ("Thư mục cục bộ", "Local folder"),
        "batch.browse": ("Chọn thư mục…", "Choose folder…"),
        "batch.choose": ("Chọn thư mục chứa ảnh kiểm tra", "Select a folder containing inspection images"),
        "batch.export": ("Xuất CSV…", "Export CSV…"),
        "batch.done": ("Hoàn tất", "Complete"),
        "batch.stopped": ("Đã dừng", "Stopped"),
        "batch.stopping": ("Đang dừng sau ảnh hiện tại…", "Stopping after the current image…"),
        "batch.recipe_changed": (
            "Công thức đã đổi trong lúc chạy lô.",
            "The recipe changed during the batch.",
        ),
        "batch.wait": ("Đang đợi hàng đợi kiểm tra…", "Waiting for the inspection queue…"),
        "batch.invalid": ("Ảnh không đọc được", "Image could not be read"),
        "batch.unavailable": ("Dịch vụ kiểm tra đã dừng.", "Inspection service has stopped."),
        "batch.csv_saved": ("Đã lưu CSV · {path}", "CSV saved · {path}"),
    }
)

BatchRow = tuple[str, Verdict, int | None, float | None, str]


class BatchPage(BasePage):
    nav_key = "nav.batch"
    _planned = Signal(int)
    _row_ready = Signal(object)
    _backpressure = Signal()

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self._rows: list[BatchRow] = []
        self._counts: Counter[Verdict] = Counter()
        self._cancel = Event()
        self._active = self._loading = False
        self._request: tuple[str, str] | None = None
        self._recipe_busy = False
        self._line_active = bridge.runner is not None
        self._status: tuple[str, dict] = ("ops.empty", {})
        self._task = BackgroundTask(self, self._finished)
        self._recipe_task = BackgroundTask(self, self._recipes_loaded)
        self._csv_task = BackgroundTask(self, self._csv_done)

        root = QVBoxLayout(self)
        fields = QGridLayout()
        root.addLayout(fields)
        self.source_label, self.recipe_label = QLabel(), QLabel()
        self.source, self.recipe = QComboBox(), QComboBox()
        self.source.addItem("", "folder")
        for line in LINES:
            self.source.addItem("", line)
        self.folder = QLineEdit()
        self.pick_button = QPushButton()
        self.pick_button.clicked.connect(self._choose_folder)
        fields.addWidget(self.source_label, 0, 0)
        fields.addWidget(self.source, 0, 1)
        fields.addWidget(self.folder, 0, 2)
        fields.addWidget(self.pick_button, 0, 3)
        fields.addWidget(self.recipe_label, 1, 0)
        fields.addWidget(self.recipe, 1, 1, 1, 2)
        fields.setColumnStretch(2, 1)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.recipe.currentIndexChanged.connect(self._controls)
        self.folder.textChanged.connect(self._controls)

        buttons = QHBoxLayout()
        self.start_button, self.stop_button, self.export_button = QPushButton(), QPushButton(), QPushButton()
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        self.export_button.clicked.connect(self._export)
        for button in (self.start_button, self.stop_button):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(self.export_button)
        root.addLayout(buttons)
        self.progress = QProgressBar(minimum=0, maximum=1, value=0)
        root.addWidget(self.progress)
        summary = QHBoxLayout()
        self.summary = {}
        for verdict in Verdict:
            label = QLabel()
            label.setStyleSheet(f"font-weight:600; color:{VERDICT_HEX[verdict.value]}")
            self.summary[verdict] = label
            summary.addWidget(label)
        summary.addStretch()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addLayout(summary)
        root.addWidget(self.status)
        self.table = make_table(4)
        root.addWidget(self.table, 1)

        self._planned.connect(self._show_plan, Qt.ConnectionType.QueuedConnection)
        self._row_ready.connect(self._append, Qt.ConnectionType.QueuedConnection)
        self._backpressure.connect(self._show_backpressure, Qt.ConnectionType.QueuedConnection)
        bridge.recipe_changed.connect(self._recipe_loaded)
        bridge.recipe_failed.connect(self._recipe_failed)
        bridge.busy_changed.connect(self._busy)
        bridge.line_state_changed.connect(self._line_state)
        self.retranslate()
        self.on_show()

    def on_show(self) -> None:
        self._recipe_task.start(self.ctx.recipes.list)
        self._controls()

    def retranslate(self) -> None:
        for widget, key in (
            (self.source_label, "batch.source"),
            (self.recipe_label, "ops.recipe"),
            (self.pick_button, "batch.browse"),
            (self.start_button, "ops.start"),
            (self.stop_button, "ops.stop"),
            (self.export_button, "batch.export"),
        ):
            widget.setText(tr(key))
        self.folder.setPlaceholderText(tr("batch.choose"))
        self.source.setItemText(0, tr("batch.folder"))
        for index, line in enumerate(LINES, start=1):
            self.source.setItemText(index, tr(f"ops.line_{line}"))
            missing = not LINES[line][1].is_file()
            self.source.model().item(index).setEnabled(not missing)
            self.source.setItemData(
                index, tr("ops.demo_missing") if missing else "", Qt.ItemDataRole.ToolTipRole
            )
        self.table.setHorizontalHeaderLabels(
            [tr(key) for key in ("ops.file", "ops.verdict", "ops.defects", "ops.time")]
        )
        for row, (_, verdict, _, _, problem) in enumerate(self._rows):
            item = self.table.item(row, 1)
            mark_verdict(item, verdict)
            item.setToolTip(tr(problem) if problem else item.text())
        self._draw_summary()
        self._set_status(self._status[0], **self._status[1])
        self._controls()

    def _recipes_loaded(self, names: list[str] | None, error: Exception | None) -> None:
        if error:
            self._set_status("ops.error", detail=str(error))
            return
        previous = self.recipe.currentText()
        self.recipe.clear()
        self.recipe.addItems(names or [])
        selected = previous or (self.ctx.recipe.name if self.ctx.recipe else self.ctx.config.active_recipe)
        self.recipe.setCurrentText(selected)
        self._source_changed()

    def _source_changed(self) -> None:
        source = self.source.currentData()
        if source in LINES:
            self.recipe.setCurrentText(LINES[source][0])
        self._controls()

    def _controls(self) -> None:
        source = self.source.currentData()
        local = source == "folder"
        self.folder.setEnabled(local and not self._active)
        self.pick_button.setEnabled(local and not self._active)
        self.source.setEnabled(not self._active)
        self.recipe.setEnabled(not self._active)
        available = (
            bool(self.folder.text().strip()) if local else source in LINES and LINES[source][1].is_file()
        )
        unlocked = (
            not self._active
            and not self._recipe_busy
            and not self._line_active
            and self.bridge.runner is None
        )
        self.start_button.setEnabled(bool(available and unlocked and self.recipe.currentText()))
        self.start_button.setToolTip(tr("ops.station_locked") if self._line_active else "")
        self.stop_button.setEnabled(self._active and not self._cancel.is_set())
        self.export_button.setEnabled(bool(self._rows) and not self._active and not self._csv_task.running)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("batch.choose"), self.folder.text())
        if folder:
            self.folder.setText(folder)

    @Slot(bool)
    def _busy(self, busy: bool) -> None:
        self._recipe_busy = busy
        self._controls()

    @Slot(str)
    def _line_state(self, state: str) -> None:
        self._line_active = state in {"RUNNING", "STARTING", "STOPPING"}
        if self._active and self._line_active:
            self._stop()
        self._controls()

    def _start(self) -> None:
        if not self.start_button.isEnabled():
            return
        self._active = True
        self.bridge.setProperty("ops_batch_active", True)
        self._cancel.clear()
        self._rows.clear()
        self._counts.clear()
        self.table.setRowCount(0)
        self.progress.setRange(0, 0)
        self._draw_summary()
        self._set_status("ops.working")
        source = self.source.currentData()
        self._request = source, self.folder.text().strip()
        recipe = self.recipe.currentText()
        self._controls()
        if self.ctx.recipe is None or recipe != self.ctx.recipe.name:
            self._loading = True
            self.bridge.load_recipe_async(recipe)
        else:
            self._launch()

    @Slot(object)
    def _recipe_loaded(self, recipe: Recipe) -> None:
        if self._loading:
            self._loading = False
            self._launch()

    @Slot(str)
    def _recipe_failed(self, error: str) -> None:
        if self._loading:
            self._loading = False
            self._finished(None, RuntimeError(error))

    def _launch(self) -> None:
        if self._cancel.is_set():
            self._finished(None, None)
        elif self._request is not None:
            source, folder = self._request
            recipe = self.ctx.recipe
            self._task.start(lambda: self._inspect(source, folder, recipe))

    def _stop(self) -> None:
        self._cancel.set()
        self._set_status("batch.stopping")
        self._controls()

    def _inspect(self, source: str, folder: str, recipe: Recipe | None) -> None:
        if source == "folder":
            items = [
                SimItem(path, path.stem.removesuffix("_test"))
                for path in sorted(Path(folder).iterdir())
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            ]
        else:
            from scripts.build_demo_assets import load_manifest

            items = load_manifest(LINES[source][1])
        self._planned.emit(len(items))
        for item in items:
            if self._cancel.is_set():
                break
            path = Path(item.image_path)
            try:
                with FileSource(path) as camera:
                    frame = camera.grab()
            except (CameraError, ImageInvalidError):
                frame = None
            if frame is None:
                self._row_ready.emit((path.name, Verdict.REVIEW, None, None, "batch.invalid"))
                continue
            context = self.ctx.make_context(
                fov_id=item.fov_id,
                serial_number=item.serial_number,
                product_code=item.product_code if source != "folder" else None,
            )
            future = None
            while future is None and not self._cancel.is_set():
                service = self.ctx.service
                if service is None or not service.running:
                    raise RuntimeError("batch.unavailable")
                if self.ctx.recipe is not recipe:
                    raise RuntimeError("batch.recipe_changed")
                with suppress(QueueFullError):
                    future = self.bridge.inspect_image(frame.image, context, str(path))
                if future is None:
                    self._backpressure.emit()
                    self._cancel.wait(0.08)
            if future is None:
                break
            # One accepted future at a time bounds the backlog regardless of service queue size.
            result = future.result()
            self._row_ready.emit((path.name, result.verdict, len(result.defects), result.total_ms, ""))

    @Slot()
    def _show_backpressure(self) -> None:
        if not self._cancel.is_set():
            self._set_status("batch.wait")

    @Slot(int)
    def _show_plan(self, count: int) -> None:
        self.progress.setRange(0, max(count, 1))
        self.progress.setValue(0)

    @Slot(object)
    def _append(self, row: BatchRow) -> None:
        self._rows.append(row)
        name, verdict, defects, ms, problem = row
        index = self.table.rowCount()
        put_row(self.table, index, (name, "", defects, None if ms is None else f"{ms:.1f}"))
        item = self.table.item(index, 1)
        mark_verdict(item, verdict)
        item.setToolTip(tr(problem) if problem else item.text())
        self._counts[verdict] += 1
        self.progress.setValue(len(self._rows))
        self._draw_summary()
        if not self._cancel.is_set():
            self._set_status("ops.working")

    def _draw_summary(self) -> None:
        for verdict, label in self.summary.items():
            count = self._counts[verdict] if self._rows else "—"
            label.setText(f"{tr(f'verdict.{verdict.value}')}  {count}")

    def _set_status(self, key: str, **fmt: object) -> None:
        self._status = key, fmt
        self.status.setText(tr(key, **fmt))

    def _finished(self, value: object, error: Exception | None) -> None:
        self._active = False
        self.bridge.setProperty("ops_batch_active", False)
        if self.progress.maximum() == 0:
            self._show_plan(0)
        if error:
            if str(error) in {"batch.unavailable", "batch.recipe_changed"}:
                self._set_status(str(error))
            else:
                self._set_status("ops.error", detail=str(error))
        else:
            self._set_status(
                "batch.stopped" if self._cancel.is_set() else "batch.done" if self._rows else "ops.empty"
            )
        self._controls()

    def _export(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(self, tr("batch.export"), "batch.csv", "CSV (*.csv)")
        if filename:
            path = Path(filename)
            rows = self._rows.copy()
            self._csv_task.start(lambda: self._export_csv(path, rows))
            self._controls()

    @staticmethod
    def _export_csv(path: Path, rows: list[BatchRow]) -> Path:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("file", "verdict", "defects", "ms", "error"))
            for name, verdict, defects, ms, problem in rows:
                safe_name = f"'{name}" if name.lstrip().startswith(("=", "+", "-", "@")) else name
                writer.writerow((safe_name, verdict.value, defects, ms, problem))
        return path

    def _csv_done(self, path: Path | None, error: Exception | None) -> None:
        if error:
            self._set_status("ops.error", detail=str(error))
        else:
            self._set_status("batch.csv_saved", path=path)
        self._controls()
