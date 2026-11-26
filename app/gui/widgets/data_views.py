"""Background tasks, filters and presentation shared by the data pages."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from datetime import datetime, time, timedelta, tzinfo
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import (
    QAbstractTableModel,
    QDate,
    QModelIndex,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableView,
    QWidget,
)

from app.gui.i18n import register, tr
from app.gui.theme import VERDICT_HEX
from core.config import AppConfig
from core.errors import ImageInvalidError
from core.models import Verdict
from database.kpi import KpiSummary
from database.repository import HistoryFilter, InspectionRepository, InspectionRow
from vision.preprocessing.image_io import load_image

register(
    {
        "data.empty": ("Chưa có dữ liệu", "No data yet"),
        "data.all": ("Tất cả", "All"),
        "data.refresh": ("Làm mới", "Refresh"),
        "data.loading": ("Đang tải…", "Loading…"),
        "data.error": ("Không thực hiện được: {detail}", "Could not complete the operation: {detail}"),
        "data.time": ("Thời gian", "Time"),
        "data.serial": ("Số sê-ri", "Serial number"),
        "data.verdict": ("Kết quả AI", "AI verdict"),
        "data.defects": ("Số lỗi", "Defects"),
        "data.duration": ("Thời gian xử lý", "Inspection time"),
        "data.date_filter": ("Khoảng ngày", "Date range"),
        "data.from": ("Từ ngày", "From"),
        "data.to": ("Đến ngày", "Through"),
        "data.shift": ("Ca", "Shift"),
        "data.product": ("Mã sản phẩm", "Product code"),
        "data.line": ("Dây chuyền", "Line"),
        "data.type": ("Loại lỗi", "Defect type"),
        "data.serial_filter": ("Tìm theo sê-ri", "Search serial"),
        "data.sim_only": ("Chỉ dữ liệu mô phỏng", "Simulated only"),
        "data.simulated": ("Mô phỏng", "Simulated"),
        "data.real": ("Thiết bị thật", "Real device"),
        "data.mode": ("Nguồn dữ liệu", "Data source"),
        "data.total": ("Tổng lượt", "Total"),
        "data.pass_rate": ("Tỷ lệ đạt", "Pass rate"),
        "data.defect_rate": ("Tỷ lệ có lỗi", "Defect rate"),
        "data.review_rate": ("Tỷ lệ xem lại", "Review rate"),
        "data.fpy": ("Đạt lần đầu (FPY)", "First-pass yield"),
        "data.fpy_tip": (
            "Cần lượt kiểm tra có sê-ri để tính FPY.",
            "FPY requires inspections with a serial number.",
        ),
        "data.mean": ("Trung bình", "Mean time"),
        "data.p95": ("P95", "P95 time"),
        "data.throughput": ("Lượt / giờ", "Units / hour"),
        "data.throughput_short": (
            "Khoảng thời gian quá ngắn. Cần ít nhất 10 phút.",
            "The time span is too short. At least 10 minutes are required.",
        ),
        "data.exported": ("Đã xuất {path}", "Exported {path}"),
        "data.exporting": ("Đang xuất báo cáo…", "Exporting report…"),
        "data.save": ("Lưu", "Save"),
        "data.search": ("Lọc", "Filter"),
        "data.date_order": (
            "Ngày bắt đầu phải trước hoặc bằng ngày kết thúc.",
            "Start date must be on or before the end date.",
        ),
    }
)


class _Work(QRunnable):
    def __init__(self, owner: Tasks, ticket: int, work: Callable[[], Any]) -> None:
        super().__init__()
        self.owner, self.ticket, self.work = owner, ticket, work

    def run(self) -> None:
        try:
            result = self.work()
        except Exception as error:
            result = error
        # The page may have closed while the job was running.
        with suppress(RuntimeError):
            self.owner.completed.emit(self.ticket, result)


class Tasks(QObject):
    """Dispatch blocking work and ignore obsolete results for the same purpose."""

    completed = Signal(int, object)

    def __init__(self, parent: QWidget, on_error: Callable[[Exception], None]) -> None:
        super().__init__(parent)
        self._on_error = on_error
        self._ticket = 0
        self._pending: dict[int, tuple[str, Callable[[Any], None]]] = {}
        self._latest: dict[str, int] = {}
        self.completed.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def run(self, key: str, work: Callable[[], Any], done: Callable[[Any], None]) -> None:
        self._ticket += 1
        self._latest[key] = self._ticket
        self._pending[self._ticket] = (key, done)
        QThreadPool.globalInstance().start(_Work(self, self._ticket, work))

    def active(self, key: str) -> bool:
        return self._latest.get(key) in self._pending

    def invalidate(self, key: str) -> None:
        self._latest.pop(key, None)

    @Slot(int, object)
    def _deliver(self, ticket: int, result: Any) -> None:
        key, done = self._pending.pop(ticket)
        if self._latest.get(key) != ticket:
            return
        if isinstance(result, Exception):
            self._on_error(result)
        else:
            done(result)


def local_time(value: datetime, zone: tzinfo) -> str:
    return value.astimezone(zone).strftime("%Y-%m-%d %H:%M:%S")


def duration(value: float | None) -> str:
    return "—" if value is None else f"{value:,.1f} ms"


def text_label() -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class DataTable(QTableView):
    def __init__(self, headers: Sequence[str], *, stretch: int = -1) -> None:
        super().__init__()
        self.data_model = _TableModel(headers, self)
        self.setModel(self.data_model)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(24)
        self.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(stretch % len(headers), QHeaderView.ResizeMode.Stretch)

    def set_rows(self, rows: Iterable[Sequence[Any]]) -> None:
        self.data_model.beginResetModel()
        self.data_model.rows = list(rows)
        self.data_model.endResetModel()

    def retranslate(self) -> None:
        self.data_model.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.data_model.headers) - 1)
        self.data_model.layoutChanged.emit()


class _TableModel(QAbstractTableModel):
    def __init__(self, headers: Sequence[str], parent: QObject) -> None:
        super().__init__(parent)
        self.headers = headers
        self.rows: list[Sequence[Any]] = []

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        return 0 if parent is not None and parent.isValid() else len(self.headers)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        value = self.rows[index.row()][index.column()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return tr(f"verdict.{value.value}") if isinstance(value, Verdict) else value
        if role == Qt.ItemDataRole.ForegroundRole and isinstance(value, Verdict):
            return QColor(VERDICT_HEX[value.value])
        return None

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> str | None:  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return tr(self.headers[section])
        return None


class HistoryFilters(QWidget):
    changed = Signal()

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        self.use_dates, self.simulated = QCheckBox(), QCheckBox()
        self.zone = cfg.factory_zone
        today = datetime.now(self.zone).date()
        date = QDate(today.year, today.month, today.day)
        self.start, self.end = (QDateEdit(date, calendarPopup=True) for _ in range(2))
        for edit in (self.start, self.end):
            edit.setDisplayFormat("yyyy-MM-dd")
            edit.setEnabled(False)
            edit.dateChanged.connect(self._notify_changed)
            self.use_dates.toggled.connect(edit.setEnabled)
        self.shift, self.verdict = QComboBox(), QComboBox()
        self.shift.addItem("", None)
        for shift in cfg.shifts:
            self.shift.addItem(shift.code, shift.code)
        self.verdict.addItem("", None)
        for verdict in Verdict:
            self.verdict.addItem("", verdict.value)
        self.product, self.line, self.defect_type, self.serial = (QLineEdit() for _ in range(4))
        self._labels = {}
        grid.addWidget(self.use_dates, 0, 0, 2, 1)
        for index, (key, widget) in enumerate(
            [
                ("from", self.start),
                ("to", self.end),
                ("shift", self.shift),
                ("verdict", self.verdict),
                ("product", self.product),
                ("line", self.line),
                ("type", self.defect_type),
                ("serial_filter", self.serial),
            ]
        ):
            row, col = (index // 4) * 2, index % 4 + 1
            label = self._labels[key] = QLabel()
            label.setBuddy(widget)
            grid.addWidget(label, row, col)
            grid.addWidget(widget, row + 1, col)
            grid.setColumnStretch(col, 1)
        grid.addWidget(self.simulated, 2, 0, 2, 1)
        for check in (self.use_dates, self.simulated):
            check.toggled.connect(self._notify_changed)
        for combo in (self.shift, self.verdict):
            combo.currentIndexChanged.connect(self._notify_changed)
        for edit in (self.product, self.line, self.defect_type, self.serial):
            edit.textChanged.connect(self._notify_changed)
            edit.setClearButtonEnabled(True)
        self.retranslate()

    def retranslate(self) -> None:
        self.use_dates.setText(tr("data.date_filter"))
        self.simulated.setText(tr("data.sim_only"))
        for key, label in self._labels.items():
            label.setText(tr(f"data.{key}"))
        self.shift.setItemText(0, tr("data.all"))
        self.verdict.setItemText(0, tr("data.all"))
        for index in range(1, self.verdict.count()):
            self.verdict.setItemText(index, tr(f"verdict.{self.verdict.itemData(index)}"))

    @Slot()
    def _notify_changed(self) -> None:
        self.changed.emit()

    def value(self) -> HistoryFilter:
        start = end = None
        if self.use_dates.isChecked():
            local_start, local_end = self.start.date().toPython(), self.end.date().toPython()
            if local_end < local_start:
                raise ValueError(tr("data.date_order"))
            start = datetime.combine(local_start, time.min, self.zone)
            end = datetime.combine(local_end + timedelta(days=1), time.min, self.zone)
        verdict = self.verdict.currentData()
        return HistoryFilter(
            start=start,
            end=end,
            shift_code=self.shift.currentData(),
            verdict=Verdict(verdict) if verdict else None,
            product_code=self.product.text().strip() or None,
            line_name=self.line.text().strip() or None,
            defect_type=self.defect_type.text().strip() or None,
            serial_contains=self.serial.text().strip() or None,
            simulated=True if self.simulated.isChecked() else None,
        )


KPI_FIELDS = (
    ("total", "data.total"),
    ("pass_count", "verdict.PASS"),
    ("fail_count", "verdict.FAIL"),
    ("review_count", "verdict.REVIEW"),
    ("pass_rate", "data.pass_rate"),
    ("fpy", "data.fpy"),
    ("mean_total_ms", "data.mean"),
    ("p95_total_ms", "data.p95"),
    ("throughput", "data.throughput"),
)


class KpiTiles(QGroupBox):
    def __init__(self, title: str, *, columns: int = 3, extra_rates: bool = False) -> None:
        super().__init__()
        self.title_key = title
        self._tiles: dict[str, tuple[str, QLabel, QLabel]] = {}
        self._summary: KpiSummary | None = None
        grid = QGridLayout(self)
        fields = KPI_FIELDS + (
            (("defect_rate", "data.defect_rate"), ("review_rate", "data.review_rate")) if extra_rates else ()
        )
        for index, (name, key) in enumerate(fields):
            row, col = (index // columns) * 2, index % columns
            label, value = QLabel(objectName="kpiTitle"), QLabel("—", objectName="kpiValue")
            color = VERDICT_HEX.get(key.removeprefix("verdict."))
            if color is not None:
                value.setStyleSheet(f"color: {color}")
            grid.addWidget(label, row, col)
            grid.addWidget(value, row + 1, col)
            grid.setColumnStretch(col, 1)
            self._tiles[name] = key, label, value
        self.retranslate()

    def retranslate(self) -> None:
        self.setTitle(tr(self.title_key))
        for key, label, _ in self._tiles.values():
            label.setText(tr(key))
        self.render(self._summary)

    def render(self, summary: KpiSummary | None) -> None:
        self._summary = summary
        for name, (_, _, label) in self._tiles.items():
            value = getattr(summary, name) if summary is not None and summary.total else None
            tooltip = ""
            if name == "fpy" and value is None:
                tooltip = tr("data.fpy_tip")
            elif name == "throughput" and value is None and summary is not None and summary.total:
                tooltip = tr("data.throughput_short")
            label.setToolTip(tooltip)
            if value is None:
                label.setText("—")
            elif name.endswith("_rate") or name == "fpy":
                label.setText(f"{value:.1%}")
            elif name.endswith("_ms"):
                label.setText(duration(value))
            elif name == "throughput":
                label.setText(f"{value:,.1f}")
            else:
                label.setText(f"{value:,}")


def filtered_rows(repository: InspectionRepository, filters: HistoryFilter) -> Iterator[InspectionRow]:
    offset = 0
    while rows := repository.query(filters, limit=500, offset=offset):
        yield from rows
        offset += len(rows)


def load_first_image(root: Path, paths: Iterable[str | Path | None]) -> np.ndarray | None:
    for candidate in paths:
        if candidate:
            try:
                return load_image(root / candidate)
            except ImageInvalidError:
                pass
    return None
