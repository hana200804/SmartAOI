"""Current-shift and daily station dashboard."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from time import monotonic
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import STATE_HEX
from app.gui.widgets.data_views import DataTable, KpiTiles, Tasks, duration, local_time, text_label
from app.services.app_context import AppContext
from database.kpi import KpiSummary
from database.repository import HistoryFilter, InspectionRow

register(
    {
        "overview.current": ("Ca hiện tại", "Current shift"),
        "overview.today": ("Hôm nay", "Today"),
        "overview.recent": ("10 lượt kiểm tra gần nhất", "10 most recent inspections"),
        "overview.status": ("Trạng thái trạm", "Station status"),
        "overview.line_inactive": ("Đã dừng", "Stopped"),
        "overview.line_active": ("Đang chạy", "Running"),
        "overview.unavailable": ("Không khả dụng", "Unavailable"),
        "overview.idle": ("Chờ", "Idle"),
        "overview.ready": ("Sẵn sàng", "Ready"),
        "overview.open": ("Đã mở", "Open"),
        "overview.closed": ("Đã đóng", "Closed"),
        "overview.busy": ("Đang xử lý", "Busy"),
        "overview.reconnecting": ("Đang kết nối lại", "Reconnecting"),
        "overview.end_of_stream": ("Hết luồng ảnh", "End of stream"),
        "overview.error": ("Lỗi", "Error"),
        "overview.stopped": ("Đã dừng", "Stopped"),
        "overview.plc_lost": ("Mất nhịp kết nối PLC", "PLC heartbeat lost"),
        "overview.disconnected": ("Mất kết nối", "Disconnected"),
        "overview.models": ("{ready}/{total} sẵn sàng", "{ready}/{total} ready"),
    }
)


class OverviewPage(BasePage):
    nav_key = "nav.overview"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        layout = QVBoxLayout(self)
        self.station = QGroupBox()
        station_layout = QHBoxLayout(self.station)
        self.states: dict[str, tuple[QLabel, QLabel]] = {}
        for key in ("data.line", "status.camera", "status.plc", "status.model"):
            name, value = QLabel(), text_label()
            name.setObjectName("kpiTitle")
            column = QVBoxLayout()
            column.addWidget(name)
            column.addWidget(value)
            station_layout.addLayout(column, 1)
            self.states[key] = (name, value)
        layout.addWidget(self.station)
        self.shift_tiles, self.today_tiles = KpiTiles("overview.current"), KpiTiles("overview.today")
        tiles = QHBoxLayout()
        tiles.addWidget(self.shift_tiles, 1)
        tiles.addWidget(self.today_tiles, 1)
        layout.addLayout(tiles)
        self.recent_title = QLabel()
        self.recent_title.setStyleSheet("font-size: 15px; font-weight: 600")
        layout.addWidget(self.recent_title)
        self.table = DataTable(
            ("data.time", "data.serial", "data.verdict", "data.defects", "data.duration", "data.mode"),
            stretch=5,
        )
        layout.addWidget(self.table, 1)
        self.status = text_label()
        layout.addWidget(self.status)
        self.tasks = Tasks(self, lambda e: self.status.setText(tr("data.error", detail=e)))
        self.rows: list[InspectionRow] | None = None
        self.stats: dict[str, Any] = self.bridge.snapshot()
        self.shift_code = ""
        self._last_refresh: float | None = None
        self._refresh_timer = QTimer(self, interval=1000, singleShot=True)
        self._refresh_timer.timeout.connect(self.refresh)
        bridge.result_ready.connect(self._queue_refresh)
        bridge.stats_updated.connect(self._show_stats)
        self.retranslate()

    def retranslate(self) -> None:
        self.station.setTitle(tr("overview.status"))
        self.recent_title.setText(tr("overview.recent"))
        for key, (label, _) in self.states.items():
            label.setText(tr(key))
        self.shift_tiles.retranslate()
        self.today_tiles.retranslate()
        if self.shift_code:
            self.shift_tiles.setTitle(f"{tr('overview.current')} · {self.shift_code}")
        self.table.retranslate()
        self._render_rows()
        self._show_stats(self.stats)

    def on_show(self) -> None:
        self.refresh()

    def _queue_refresh(self, _result: object, _image: object) -> None:
        if self.isVisible() and not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def refresh(self) -> None:
        now_tick = monotonic()
        if self._last_refresh is not None and now_tick - self._last_refresh < 1.0:
            self._refresh_timer.start(max(1, 1001 - int((now_tick - self._last_refresh) * 1000)))
            return
        if self.tasks.active("overview"):
            self._refresh_timer.start()
            return
        self._last_refresh = now_tick
        now = datetime.now()
        code = self.ctx.config.shift_for(now)
        shift = next(shift for shift in self.ctx.config.shifts if shift.code == code)
        start = datetime.combine(now.date(), shift.start)
        if start > now:
            start -= timedelta(days=1)
        today = datetime.combine(now.date(), time.min).astimezone()
        end = now.astimezone()
        kpi, repo = self.ctx.kpi, self.ctx.repository
        self.tasks.run(
            "overview",
            lambda: (
                code,
                kpi.summary(HistoryFilter(start=start.astimezone(), end=end, shift_code=code)),
                kpi.summary(HistoryFilter(start=today, end=end)),
                repo.query(limit=10),
            ),
            self._apply,
        )

    def _apply(self, data: tuple[str, KpiSummary, KpiSummary, list[InspectionRow]]) -> None:
        self.shift_code, shift, today, self.rows = data
        self.shift_tiles.setTitle(f"{tr('overview.current')} · {self.shift_code}")
        self.shift_tiles.render(shift)
        self.today_tiles.render(today)
        self._render_rows()

    def _render_rows(self) -> None:
        if self.rows is None:
            return
        self.table.set_rows(
            (
                local_time(row.started_at),
                row.serial_number or "—",
                row.verdict,
                row.defect_count,
                duration(row.total_ms),
                tr("data.simulated" if row.simulated else "data.real"),
            )
            for row in self.rows
        )
        self.status.setText("" if self.rows else tr("data.empty"))

    def _show_stats(self, stats: dict[str, Any]) -> None:
        self.stats = stats
        line = stats.get("line") or {}
        camera, plc = line.get("camera_state"), line.get("station_state")
        inspectors = stats.get("inspectors") or []
        ready = sum(bool(item["available"]) for item in inspectors)
        line_name = stats.get("line_name") or self.ctx.config.line_name
        mode = tr("data.simulated" if line.get("simulated", stats.get("plc_mode") == "sim") else "data.real")
        line_state = "error" if line.get("error") else "ok" if line else "off"
        for key, value, state in [
            (
                "data.line",
                f"{line_name} · {mode} · {tr('overview.error' if line_state == 'error' else 'overview.line_active' if line else 'overview.line_inactive')}",
                line_state,
            ),
            (
                "status.camera",
                tr(f"overview.{str(camera or 'idle').lower()}"),
                "ok" if camera == "OPEN" else "warn" if camera else "off",
            ),
            (
                "status.plc",
                tr(f"overview.{str(plc or 'idle').lower()}"),
                "ok" if plc in {"READY", "BUSY", "IDLE"} else "error" if plc else "off",
            ),
            (
                "status.model",
                tr("overview.models", ready=ready, total=len(inspectors))
                if inspectors
                else tr("overview.unavailable"),
                "ok" if inspectors and ready == len(inspectors) else "error" if inspectors else "off",
            ),
        ]:
            label = self.states[key][1]
            label.setText(value)
            label.setStyleSheet(f"border-left: 3px solid {STATE_HEX[state]}; padding-left: 7px")
