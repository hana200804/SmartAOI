"""System events, audit records, and the local application log."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QModelIndex, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy import select

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.widgets.data_views import DataTable, Tasks, local_time, text_label
from app.services.app_context import AppContext
from database.models import SystemEvent
from database.repository import AuditRow, EventRow
from database.session import as_utc

register(
    {
        "logs.events": ("Sự kiện hệ thống", "System events"),
        "logs.audit": ("Nhật ký thay đổi", "Audit log"),
        "logs.file": ("Tệp nhật ký", "Log file"),
        "logs.level": ("Mức độ", "Level"),
        "logs.component": ("Thành phần", "Component"),
        "logs.code": ("Mã", "Code"),
        "logs.message": ("Thông báo", "Message"),
        "logs.actor": ("Người thao tác", "Actor"),
        "logs.action": ("Hành động", "Action"),
        "logs.entity": ("Đối tượng", "Entity"),
        "logs.identifier": ("Mã đối tượng", "Entity ID"),
        "logs.tail": ("500 dòng cuối của {path}", "Last 500 lines of {path}"),
        "logs.no_file": ("Chưa có tệp nhật ký.", "No log file yet."),
        "logs.level_DEBUG": ("Gỡ lỗi", "Debug"),
        "logs.level_INFO": ("Thông tin", "Info"),
        "logs.level_WARNING": ("Cảnh báo", "Warning"),
        "logs.level_ERROR": ("Lỗi", "Error"),
        "logs.level_CRITICAL": ("Nghiêm trọng", "Critical"),
        "logs.action_review": ("Xét duyệt", "Review"),
        "logs.action_save": ("Lưu", "Save"),
        "logs.action_delete": ("Xóa", "Delete"),
        "logs.entity_inspection": ("Lượt kiểm tra", "Inspection"),
        "logs.entity_recipe": ("Công thức", "Recipe"),
        "logs.entity_settings": ("Cài đặt", "Settings"),
    }
)

_LOG_LIMIT = 500


def _events(ctx: AppContext, level: str | None, component: str) -> list[EventRow]:
    if not component:
        return ctx.repository.events(limit=_LOG_LIMIT, level=level)
    statement = (
        select(SystemEvent)
        .where(SystemEvent.component.icontains(component, autoescape=True))
        .order_by(SystemEvent.ts.desc(), SystemEvent.id.desc())
        .limit(_LOG_LIMIT)
    )
    if level:
        statement = statement.where(SystemEvent.level == level)
    with ctx.db.session() as session:
        return [
            EventRow(row.id, as_utc(row.ts), row.level, row.component, row.code, row.message)
            for row in session.scalars(statement)
        ]


def _tail(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            offset = stream.seek(0, 2)
            chunks = []
            newlines = 0
            while offset and newlines <= _LOG_LIMIT:
                size = min(offset, 8192)
                offset -= size
                stream.seek(offset)
                chunk = stream.read(size)
                newlines += chunk.count(b"\n")
                chunks.append(chunk)
    except FileNotFoundError:
        return None
    lines = b"".join(reversed(chunks)).splitlines()[-_LOG_LIMIT:]
    return b"\n".join(lines).decode("utf-8", errors="replace")


class LogsPage(BasePage):
    nav_key = "nav.logs"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self.events: list[EventRow] = []
        self.audits: list[AuditRow] = []
        self.log_path = ctx.root / "logs" / "smartaoi.log"

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        events_page, audit_page, file_page = QWidget(), QWidget(), QWidget()
        for widget in (events_page, audit_page, file_page):
            self.tabs.addTab(widget, "")
        events_layout = QVBoxLayout(events_page)
        controls = QHBoxLayout()
        self.level_label, self.component_label = QLabel(), QLabel()
        self.level = QComboBox()
        self.level.addItem("", None)
        for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            self.level.addItem("", level)
        self.component = QLineEdit(clearButtonEnabled=True)
        self.level_label.setBuddy(self.level)
        self.component_label.setBuddy(self.component)
        for widget in (self.level_label, self.level, self.component_label, self.component):
            controls.addWidget(widget, int(widget is self.component))
        events_layout.addLayout(controls)
        self.events_table = DataTable(
            ("data.time", "logs.level", "logs.component", "logs.code", "logs.message")
        )
        events_layout.addWidget(self.events_table)

        audit_layout = QVBoxLayout(audit_page)
        self.audit_table = DataTable(
            ("data.time", "logs.actor", "logs.action", "logs.entity", "logs.identifier")
        )
        audit_layout.addWidget(self.audit_table, 2)
        self.audit_detail = QPlainTextEdit(readOnly=True)
        audit_layout.addWidget(self.audit_detail, 1)

        file_layout = QVBoxLayout(file_page)
        file_controls = QHBoxLayout()
        self.file_label, self.file_refresh = text_label(), QPushButton()
        file_controls.addWidget(self.file_label, 1)
        file_controls.addWidget(self.file_refresh)
        file_layout.addLayout(file_controls)
        self.file_tail = QPlainTextEdit(readOnly=True)
        self.file_tail.setMaximumBlockCount(_LOG_LIMIT)
        file_layout.addWidget(self.file_tail, 1)
        self.status = text_label()
        layout.addWidget(self.status)

        self.tasks = Tasks(self, self._error)
        self.timer = QTimer(self, interval=2000)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self.filter_timer = QTimer(self, interval=250, singleShot=True)
        self.filter_timer.timeout.connect(self.refresh)
        self.tabs.currentChanged.connect(self.refresh)
        self.file_refresh.clicked.connect(self.refresh)
        self.level.currentIndexChanged.connect(self._filter)
        self.component.textChanged.connect(self._filter)
        self.audit_table.selectionModel().currentRowChanged.connect(self._audit_selection)
        self.retranslate()

    def retranslate(self) -> None:
        for index, key in enumerate(("events", "audit", "file")):
            self.tabs.setTabText(index, tr(f"logs.{key}"))
        self.level_label.setText(tr("logs.level"))
        self.component_label.setText(tr("logs.component"))
        self.level.setItemText(0, tr("data.all"))
        for index in range(1, self.level.count()):
            self.level.setItemText(index, tr(f"logs.level_{self.level.itemData(index)}"))
        self.file_refresh.setText(tr("data.refresh"))
        self.file_label.setText(tr("logs.tail", path="logs/smartaoi.log"))
        self.events_table.retranslate()
        self.audit_table.retranslate()
        self._show_events(self.events)
        if self.audits:
            self._show_audit(self.audits)

    def on_show(self) -> None:
        self.refresh()

    def _filter(self) -> None:
        self.tasks.invalidate("events")
        self.filter_timer.start()

    def _poll(self) -> None:
        if self.isVisible() and not self.filter_timer.isActive():
            self.refresh()

    def refresh(self) -> None:
        index = self.tabs.currentIndex()
        key = ("events", "audit", "tail")[index]
        if self.tasks.active(key):
            return
        if index == 0:
            level, component = self.level.currentData(), self.component.text().strip()
            self.tasks.run(key, lambda: _events(self.ctx, level, component), self._show_events)
        elif index == 1:
            self.tasks.run(key, lambda: self.ctx.repository.audit_entries(limit=_LOG_LIMIT), self._show_audit)
        else:
            self.tasks.run(key, lambda: _tail(self.log_path), self._show_tail)

    def _show_events(self, rows: list[EventRow]) -> None:
        if rows != self.events or len(self.events_table.data_model.rows) != len(rows):
            self.events = rows
        self.events_table.set_rows(
            (
                local_time(row.ts, self.ctx.config.factory_zone),
                tr(f"logs.level_{row.level}")
                if row.level
                in {
                    "DEBUG",
                    "INFO",
                    "WARNING",
                    "ERROR",
                    "CRITICAL",
                }
                else row.level,
                row.component,
                row.code,
                row.message,
            )
            for row in rows
        )
        if self.tabs.currentIndex() == 0:
            self.status.setText("" if rows else tr("data.empty"))

    def _show_audit(self, rows: list[AuditRow]) -> None:
        current = self.audit_table.currentIndex()
        selected_id = self.audits[current.row()].id if current.isValid() and self.audits else None
        self.audits = rows
        self.audit_table.set_rows(
            (
                local_time(row.ts, self.ctx.config.factory_zone),
                row.actor,
                tr(f"logs.action_{row.action}") if row.action in {"review", "save", "delete"} else row.action,
                tr(f"logs.entity_{row.entity}")
                if row.entity in {"inspection", "recipe", "settings"}
                else row.entity,
                row.entity_id,
            )
            for row in rows
        )
        if rows:
            index = next((i for i, row in enumerate(rows) if row.id == selected_id), 0)
            self.audit_table.selectRow(index)
        else:
            self.audit_detail.clear()
        if self.tabs.currentIndex() == 1:
            self.status.setText("" if rows else tr("data.empty"))

    def _audit_selection(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            details = self.audits[current.row()].details
            self.audit_detail.setPlainText(json.dumps(details, ensure_ascii=False, indent=2))

    def _show_tail(self, content: str | None) -> None:
        if content != self.file_tail.toPlainText():
            self.file_tail.setPlainText(content or "")
            scrollbar = self.file_tail.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        if self.tabs.currentIndex() == 2:
            self.status.setText("" if content else tr("logs.no_file" if content is None else "data.empty"))

    def _error(self, error: Exception) -> None:
        self.status.setText(tr("data.error", detail=error))
