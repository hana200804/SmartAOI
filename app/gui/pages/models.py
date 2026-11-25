"""Inspect the runtime model status and local evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl, Slot
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.ops_common import BackgroundTask, make_table, put_row
from app.services.app_context import AppContext
from core.recipe import Recipe

register(
    {
        "models.inspectors": ("Bộ kiểm tra của công thức đang dùng", "Active recipe inspectors"),
        "models.reload": ("Tải lại công thức", "Reload recipe"),
        "models.name": ("Tên", "Name"),
        "models.availability": ("Trạng thái", "Availability"),
        "models.available": ("Có sẵn", "Available"),
        "models.unavailable": ("Không có sẵn", "Unavailable"),
        "models.version": ("Phiên bản", "Version"),
        "models.detail": ("Chi tiết", "Detail"),
        "models.files": ("Tệp model", "Model files"),
        "models.size": ("Dung lượng", "Size"),
        "models.modified": ("Sửa đổi", "Modified"),
        "models.reports": ("Báo cáo đánh giá và benchmark", "Evaluation and benchmark reports"),
        "models.report": ("Báo cáo JSON", "JSON report"),
        "models.metrics": ("Chỉ số trong báo cáo", "Reported metrics"),
        "models.open_report": ("Mở JSON đã chọn", "Open selected JSON"),
        "models.warning": (
            "Model không có sẵn → sản phẩm chuyển sang {verdict}.",
            "Model unavailable → units go to {verdict}.",
        ),
        "models.unreadable": ("Không đọc được tệp", "Could not read file"),
    }
)


def _numeric_metrics(value: Any, key: str = "") -> Iterator[tuple[str, int | float]]:
    if isinstance(value, dict):
        for name, child in value.items():
            yield from _numeric_metrics(child, f"{key}.{name}" if key else name)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _numeric_metrics(child, f"{key}[{index}]")
    elif type(value) in (int, float) and key:
        yield key, value


def _metric_rank(metric: tuple[str, int | float]) -> int:
    key = metric[0].lower()
    if any(section in key for section in ("environment.", "arguments.", "config.", "tuning.")):
        return 2
    if any(
        name in key for name in ("p95", "auroc", "aupr", "map50", "recall", "precision", "accuracy", ".f1")
    ):
        return 0
    return 1


def _read_artifacts(root: Path) -> tuple[list[tuple], list[tuple]]:
    files = []
    model_root = root / "models"
    for path in sorted(model_root.rglob("*")):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(model_root).parts):
            continue
        name = str(path.relative_to(model_root))
        try:
            stat = path.stat()
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()[:12]
            files.append((name, stat.st_size, datetime.fromtimestamp(stat.st_mtime), digest))
        except OSError:
            files.append((name, None, None, None))
    reports = []
    for folder in ("evaluation", "benchmarks"):
        for path in sorted((root / folder / "reports").glob("*.json")):
            try:
                metrics = sorted(
                    _numeric_metrics(json.loads(path.read_text(encoding="utf-8"))), key=_metric_rank
                )
            except (OSError, ValueError, RecursionError):
                metrics = None
            reports.append((path, metrics))
    return files, reports


class ModelsPage(BasePage):
    nav_key = "nav.models"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self._busy = False
        self._line_active = bridge.runner is not None
        self._error = ""
        self._files: list[tuple] = []
        self._reports: list[tuple] = []
        self._task = BackgroundTask(self, self._artifacts_loaded)

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        self.inspectors_heading, self.recipe_label = QLabel(), QLabel()
        self.inspectors_heading.setStyleSheet("font-weight:600")
        self.reload_button = QPushButton()
        self.reload_button.clicked.connect(self._reload)
        top.addWidget(self.inspectors_heading)
        top.addWidget(self.recipe_label)
        top.addStretch()
        top.addWidget(self.reload_button)
        root.addLayout(top)
        self.warning = QLabel(wordWrap=True)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.setStyleSheet(f"color:{VERDICT_HEX['REVIEW']}; font-weight:600")
        root.addWidget(self.warning)
        self.inspectors = make_table(4, stretch=3)
        root.addWidget(self.inspectors, 2)

        self.files_heading = QLabel()
        self.files_table = make_table(4)
        root.addWidget(self.files_heading)
        root.addWidget(self.files_table, 3)

        reports_top = QHBoxLayout()
        self.reports_heading = QLabel()
        reports_top.addWidget(self.reports_heading)
        reports_top.addStretch()
        self.report_button = QPushButton()
        self.report_button.setEnabled(False)
        self.report_button.clicked.connect(self._open_report)
        reports_top.addWidget(self.report_button)
        root.addLayout(reports_top)
        self.reports_table = make_table(2, stretch=1)
        self.reports_table.itemSelectionChanged.connect(self._report_selection)
        self.reports_table.cellDoubleClicked.connect(lambda *_: self._open_report())
        root.addWidget(self.reports_table, 4)

        bridge.recipe_changed.connect(self._recipe_changed)
        bridge.recipe_failed.connect(self._recipe_failed)
        bridge.busy_changed.connect(self._busy_changed)
        bridge.line_state_changed.connect(self._line_state)
        self.retranslate()
        self.on_show()

    def on_show(self) -> None:
        self._task.start(lambda: _read_artifacts(self.ctx.root))
        self._controls()

    def retranslate(self) -> None:
        self.inspectors_heading.setText(tr("models.inspectors"))
        self.reload_button.setText(tr("models.reload"))
        self.report_button.setText(tr("models.open_report"))
        self.files_heading.setText(tr("models.files"))
        self.reports_heading.setText(tr("models.reports"))
        for table, labels in (
            (self.inspectors, ("models.name", "models.availability", "models.version", "models.detail")),
            (self.files_table, ("ops.file", "models.size", "models.modified", "SHA-256")),
            (self.reports_table, ("models.report", "models.metrics")),
        ):
            table.setHorizontalHeaderLabels([tr(label) for label in labels])
        self._show_inspectors()
        self._show_artifacts()
        self._controls()

    def _show_inspectors(self) -> None:
        self.inspectors.setRowCount(0)
        recipe = self.ctx.recipe
        self.recipe_label.setText(f"· {recipe.name} v{recipe.version}" if recipe else "")
        for row, status in enumerate(self.ctx.inspector_status):
            availability = tr("models.available" if status.available else "models.unavailable")
            put_row(self.inspectors, row, (status.name, availability, status.version, status.detail or None))
            self.inspectors.item(row, 1).setForeground(
                QColor(VERDICT_HEX["PASS" if status.available else "REVIEW"])
            )
        if not self.ctx.inspector_status:
            put_row(self.inspectors, 0, (tr("ops.empty"),))
        unavailable = any(not status.available for status in self.ctx.inspector_status)
        verdict = recipe.rules.on_system_error if recipe else "REVIEW"
        self.warning.setText(
            tr("ops.error", detail=self._error)
            if self._error
            else tr("models.warning", verdict=tr(f"verdict.{verdict}"))
            if unavailable
            else ""
        )
        self.warning.setVisible(bool(self.warning.text()))

    def _artifacts_loaded(self, value: tuple | None, error: Exception | None) -> None:
        if error:
            self._error = str(error)
            self._show_inspectors()
        else:
            self._files, self._reports = value
            self._show_artifacts()

    def _show_artifacts(self) -> None:
        self.files_table.setRowCount(0)
        self.reports_table.setRowCount(0)
        for row, (name, size, modified, digest) in enumerate(self._files):
            put_row(
                self.files_table,
                row,
                (
                    name,
                    f"{size:,} B" if size is not None else None,
                    modified.strftime("%Y-%m-%d %H:%M") if modified else None,
                    digest or tr("models.unreadable"),
                ),
            )
        if not self._files:
            put_row(self.files_table, 0, (tr("ops.empty"),))
        for row, (path, metrics) in enumerate(self._reports):
            entries = [f"{key} = {number}" for key, number in (metrics or [])[:15]]
            values = "   ·   ".join(entries[:3])
            put_row(
                self.reports_table,
                row,
                (
                    str(path.relative_to(self.ctx.root)),
                    tr("models.unreadable") if metrics is None else values or tr("ops.empty"),
                ),
            )
            if entries:
                self.reports_table.item(row, 1).setToolTip("\n".join(entries))
        if not self._reports:
            put_row(self.reports_table, 0, (tr("ops.empty"),))
        self._report_selection()

    def _report_selection(self) -> None:
        row = self.reports_table.currentRow()
        self.report_button.setEnabled(0 <= row < len(self._reports))

    def _open_report(self) -> None:
        row = self.reports_table.currentRow()
        if 0 <= row < len(self._reports):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._reports[row][0])))

    def _controls(self) -> None:
        locked = (
            self._line_active or self.bridge.runner is not None or self.bridge.property("ops_batch_active")
        )
        self.reload_button.setEnabled(not self._busy and not locked)
        self.reload_button.setToolTip(tr("ops.station_locked") if locked else "")

    def _reload(self) -> None:
        self._controls()
        if self.reload_button.isEnabled():
            self._error = ""
            self.bridge.load_recipe_async(self.ctx.recipe.name if self.ctx.recipe else None)

    @Slot(str)
    def _line_state(self, state: str) -> None:
        self._line_active = state in {"STARTING", "RUNNING", "STOPPING"}
        self._controls()

    @Slot(bool)
    def _busy_changed(self, busy: bool) -> None:
        self._busy = busy
        self._controls()

    @Slot(object)
    def _recipe_changed(self, recipe: Recipe) -> None:
        self._error = ""
        self._show_inspectors()
        self.on_show()

    @Slot(str)
    def _recipe_failed(self, error: str) -> None:
        self._error = error
        self._show_inspectors()
