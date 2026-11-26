"""Shared controls and asynchronous tasks for operations pages."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from threading import Thread
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

from app.gui.i18n import register, tr
from app.gui.theme import VERDICT_HEX
from core.models import Verdict

log = logging.getLogger(__name__)

register(
    {
        "ops.empty": ("Chưa có dữ liệu", "No data yet"),
        "ops.start": ("Bắt đầu", "Start"),
        "ops.stop": ("Dừng", "Stop"),
        "ops.file": ("Tệp", "File"),
        "ops.recipe": ("Công thức", "Recipe"),
        "ops.verdict": ("Kết quả", "Verdict"),
        "ops.defects": ("Lỗi phát hiện", "Defects"),
        "ops.time": ("Thời gian (ms)", "Time (ms)"),
        "ops.working": ("Đang xử lý…", "Working…"),
        "ops.error": ("Lỗi · {detail}", "Error · {detail}"),
        "ops.image_filter": ("Ảnh (*.png *.jpg *.jpeg *.bmp)", "Images (*.png *.jpg *.jpeg *.bmp)"),
        "ops.demo_missing": (
            "Thiếu manifest. Tạo bằng .venv/bin/python scripts/build_demo_assets.py",
            "Manifest missing. Build it with .venv/bin/python scripts/build_demo_assets.py",
        ),
        "ops.no_recipe": ("Hãy tải một công thức kiểm tra.", "Load an inspection recipe."),
        "ops.station_locked": (
            "Dừng dây chuyền hoặc lô đang chạy trước.",
            "Stop the active line or batch first.",
        ),
        "ops.ready": ("Sẵn sàng", "Ready"),
        "ops.line_deeppcb": ("DeepPCB · PCB trần", "DeepPCB · Bare PCB"),
        "ops.line_visa": ("VisA · PCB lắp ráp", "VisA · Assembled PCB"),
        "ops.state.OPEN": ("Đang mở", "Open"),
        "ops.state.CLOSED": ("Đã đóng", "Closed"),
        "ops.state.ERROR": ("Lỗi", "Error"),
        "ops.state.RECONNECTING": ("Đang kết nối lại", "Reconnecting"),
        "ops.state.END_OF_STREAM": ("Hết luồng ảnh", "End of stream"),
        "ops.state.STARTING": ("Đang khởi động", "Starting"),
        "ops.state.RUNNING": ("Đang chạy", "Running"),
        "ops.state.STOPPING": ("Đang dừng", "Stopping"),
        "ops.state.STOPPED": ("Đã dừng", "Stopped"),
        "ops.state.IDLE": ("Chờ", "Idle"),
        "ops.state.READY": ("Sẵn sàng", "Ready"),
        "ops.state.BUSY": ("Đang kiểm tra", "Inspecting"),
        "ops.state.PLC_LOST": ("Mất heartbeat PLC", "PLC heartbeat lost"),
        "ops.state.DISCONNECTED": ("Mất kết nối", "Disconnected"),
    }
)


class BackgroundTask(QObject):
    """One in-flight task with results delivered to its owning Qt thread."""

    done = Signal(object, object)

    def __init__(self, owner: QObject, completed: Callable[[Any, Exception | None], None]) -> None:
        super().__init__(owner)
        self.running = False
        self._completed = completed
        self.done.connect(self._finish, Qt.ConnectionType.QueuedConnection)

    def start(self, work: Callable[[], Any]) -> bool:
        if self.running:
            return False
        self.running = True

        def run() -> None:
            value, error = None, None
            try:
                value = work()
            except Exception as exc:
                error = exc
            try:
                self.done.emit(value, error)
            except RuntimeError:
                log.debug("Operations page was closed before completion")

        Thread(target=run, name="gui-operations", daemon=True).start()
        return True

    @Slot(object, object)
    def _finish(self, value: Any, error: Exception | None) -> None:
        self.running = False
        self._completed(value, error)


def make_table(columns: int, *, stretch: int = 0) -> QTableWidget:
    table = QTableWidget(0, columns)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(27)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return table


def put_row(table: QTableWidget, row: int, values: Iterable[object]) -> None:
    if row >= table.rowCount():
        table.insertRow(row)
    for column, value in enumerate(values):
        text = "—" if value is None else str(value)
        item = QTableWidgetItem(text)
        item.setToolTip(text)
        table.setItem(row, column, item)


def mark_verdict(item: QTableWidgetItem, verdict: Verdict) -> None:
    item.setText(tr(f"verdict.{verdict.value}"))
    item.setForeground(QColor(VERDICT_HEX[verdict.value]))


def state_text(state: str | None) -> str:
    return tr(f"ops.state.{state}") if state else "—"
