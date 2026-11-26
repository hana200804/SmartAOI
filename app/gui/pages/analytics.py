"""Filtered quality metrics and inspection distributions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from sqlalchemy import select

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.data_views import HistoryFilters, KpiTiles, Tasks, text_label
from app.services.app_context import AppContext
from database.export import export_excel
from database.kpi import KpiSummary
from database.models import Inspection
from database.repository import HistoryFilter, history_conditions
from database.session import as_utc

register(
    {
        "analytics.kpi": ("Chỉ số chất lượng", "Quality metrics"),
        "analytics.pareto": ("Pareto theo loại lỗi", "Defect Pareto"),
        "analytics.trend": ("Kết quả theo thời gian", "Verdict trend"),
        "analytics.histogram": ("Phân bố thời gian xử lý", "Inspection time distribution"),
        "analytics.split": ("Phân bố kết quả AI", "AI verdict distribution"),
        "analytics.hour": ("Theo giờ", "By hour"),
        "analytics.day": ("Theo ngày", "By day"),
        "analytics.shift": ("Theo ca", "By shift"),
        "analytics.bucket": ("Nhóm thời gian", "Time grouping"),
        "analytics.shift_local": ("Ca theo giờ địa phương", "Shift (local time)"),
        "analytics.time_utc": ("Thời gian (UTC)", "Time (UTC)"),
        "analytics.cumulative": ("Tích lũy (%)", "Cumulative (%)"),
        "analytics.milliseconds": ("Thời gian (ms)", "Time (ms)"),
        "analytics.export": ("Xuất Excel", "Export Excel"),
    }
)

_Bucket = Literal["hour", "day", "shift"]
_VERDICTS = ("PASS", "FAIL", "REVIEW")
_TrendRow = tuple[datetime, int, int, int, int]


@dataclass
class _Analytics:
    summary: KpiSummary
    pareto: list[tuple[str, int, float]]
    trend: list[_TrendRow]
    histogram: tuple[np.ndarray, np.ndarray] | None
    bucket: _Bucket
    shift_codes: list[str]


def _calculate(ctx: AppContext, filters: HistoryFilter, bucket: _Bucket) -> _Analytics:
    statement = select(Inspection.total_ms).where(
        *history_conditions(filters), Inspection.total_ms.is_not(None)
    )
    with ctx.db.session() as session:
        samples = np.fromiter(session.scalars(statement), dtype=float)
    histogram = (
        np.histogram(samples, bins=min(30, max(1, int(np.sqrt(samples.size))))) if samples.size else None
    )
    if bucket == "shift":
        trend, shift_codes = _shift_trend(ctx, filters)
    else:
        trend, shift_codes = ctx.kpi.trend(filters, bucket), []
    return _Analytics(
        ctx.kpi.summary(filters), ctx.kpi.pareto(filters), trend, histogram, bucket, shift_codes
    )


def _shift_trend(ctx: AppContext, filters: HistoryFilter) -> tuple[list[_TrendRow], list[str]]:
    """Group persisted shift codes by their start date in local station time."""
    starts = {shift.code: shift.start for shift in ctx.config.shifts}
    statement = select(Inspection.started_at, Inspection.shift_code, Inspection.verdict).where(
        *history_conditions(filters)
    )
    grouped: dict[tuple[datetime, str], Counter[str]] = defaultdict(Counter)
    with ctx.db.session() as session:
        for timestamp, code, verdict in session.execute(statement.execution_options(yield_per=1000)):
            local = as_utc(timestamp).astimezone().replace(tzinfo=None)
            start = datetime.combine(local.date(), starts.get(code, time.min))
            if start > local:
                start -= timedelta(days=1)
            grouped[start, code][verdict.value] += 1
    trend, codes = [], []
    for (start, code), counts in sorted(grouped.items()):
        trend.append((start, counts.total(), counts["PASS"], counts["FAIL"], counts["REVIEW"]))
        codes.append(code)
    return trend, codes


class AnalyticsPage(BasePage):
    nav_key = "nav.analytics"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self.data: _Analytics | None = None
        self._closing = False
        self.pareto_data: list[tuple[str, int, float]] = []

        layout = QVBoxLayout(self)
        self.filters = HistoryFilters(ctx.config)
        layout.addWidget(self.filters)
        controls = QHBoxLayout()
        self.bucket_label, self.bucket = QLabel(), QComboBox()
        self.bucket_label.setBuddy(self.bucket)
        for group in ("hour", "day", "shift"):
            self.bucket.addItem("", group)
        self.refresh_button, self.export_button = QPushButton(), QPushButton()
        for widget in (self.bucket_label, self.bucket, self.refresh_button):
            controls.addWidget(widget)
        controls.addStretch()
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        self.tiles = KpiTiles("analytics.kpi", columns=6, extra_rates=True)
        layout.addWidget(self.tiles)

        charts = QGridLayout()
        self.pareto, self.trend, self.histogram, self.split = (pg.PlotWidget() for _ in range(4))
        for i, chart in enumerate((self.pareto, self.trend, self.histogram, self.split)):
            chart.setMinimumHeight(160)
            chart.getPlotItem().hideButtons()
            chart.setMenuEnabled(False)
            chart.showGrid(y=True, alpha=0.15)
            charts.addWidget(chart, i // 2, i % 2)
        for chart in (self.pareto, self.trend, self.split):
            chart.getAxis("bottom").setTicks([[]])
        layout.addLayout(charts, 1)
        plot = self.pareto.getPlotItem()
        plot.showAxis("right")

        self.status = text_label()
        layout.addWidget(self.status)
        self.tasks = Tasks(self, self._error)
        self.timer = QTimer(self, interval=250, singleShot=True)
        self.timer.timeout.connect(self.refresh)
        self.filters.changed.connect(self._schedule)
        self.bucket.currentIndexChanged.connect(self._schedule)
        self.refresh_button.clicked.connect(self.refresh)
        self.export_button.clicked.connect(self._export)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.aboutToQuit.connect(self._close_charts)
        self.retranslate()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._close_charts()
        super().closeEvent(event)

    def _close_charts(self) -> None:
        if self._closing:
            return
        self._closing = True
        self.timer.stop()
        self.tasks.invalidate("charts")
        # Release pyqtgraph layouts before Qt destroys their child scenes.
        for chart in (self.pareto, self.trend, self.histogram, self.split):
            chart.close()
            chart.deleteLater()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.StyleChange and hasattr(self, "pareto") and not self._closing:
            self._apply_plot_theme()

    def _apply_plot_theme(self) -> None:
        dark = self.ctx.config.theme == "dark"
        background, foreground = ("#1e2227", "#e6e8eb") if dark else ("#ffffff", "#1f2328")
        for chart, key in (
            (self.pareto, "pareto"),
            (self.trend, "trend"),
            (self.histogram, "histogram"),
            (self.split, "split"),
        ):
            chart.setBackground(background)
            chart.setTitle(tr(f"analytics.{key}"), color=foreground, size="11pt")
            for side in ("left", "bottom", "right"):
                axis = chart.getAxis(side)
                axis.setPen(foreground)
                axis.setTextPen(foreground)
                axis.labelStyle["color"] = foreground
                axis.setLabel(axis.labelText, units=axis.labelUnits, **axis.labelStyle)

    def retranslate(self) -> None:
        self.filters.retranslate()
        self.tiles.retranslate()
        self.bucket_label.setText(tr("analytics.bucket"))
        for index in range(self.bucket.count()):
            self.bucket.setItemText(index, tr(f"analytics.{self.bucket.itemData(index)}"))
        self.refresh_button.setText(tr("data.refresh"))
        self.export_button.setText(tr("analytics.export"))
        self.pareto.setLabel("left", tr("data.defects"))
        self.pareto.setLabel("right", tr("analytics.cumulative"))
        self.trend.setLabel("bottom", tr("analytics.time_utc"))
        self.histogram.setLabel("bottom", tr("analytics.milliseconds"))
        for chart in (self.trend, self.histogram, self.split):
            chart.setLabel("left", tr("data.total"))
        self._apply_plot_theme()
        self._draw()
        if self.data is None:
            self.status.setText(tr("data.empty"))

    def on_show(self) -> None:
        self.refresh()

    def _schedule(self) -> None:
        self.tasks.invalidate("charts")
        self.timer.start()

    def refresh(self) -> None:
        self.timer.stop()
        try:
            filters = self.filters.value()
        except ValueError as error:
            self._error(error)
            return
        bucket = cast(_Bucket, self.bucket.currentData())
        self.status.setText(tr("data.loading"))
        self.tasks.run("charts", lambda: _calculate(self.ctx, filters, bucket), self._apply_data)

    def _apply_data(self, data: _Analytics) -> None:
        self.data, self.pareto_data = data, data.pareto
        self.tiles.render(data.summary)
        self._draw()
        self.status.setText("" if data.summary.total else tr("data.empty"))

    def _draw(self) -> None:
        for chart in (self.pareto, self.trend, self.histogram, self.split):
            chart.clear()
            chart.enableAutoRange()
        for chart in (self.pareto, self.trend, self.split):
            chart.getAxis("bottom").setTicks([[]])
        self.pareto.getAxis("right").setTicks([[]])
        data = self.data
        axis_key = "analytics.shift_local" if data and data.bucket == "shift" else "analytics.time_utc"
        self.trend.setLabel("bottom", tr(axis_key))
        if data is None or not data.summary.total:
            return

        if data.pareto:
            kinds, counts, cumulative = zip(*data.pareto, strict=True)
            x = np.arange(len(kinds))
            self.pareto.addItem(pg.BarGraphItem(x=x, height=counts, width=0.65, brush="#3d86d6", pen=None))
            self.pareto.getAxis("bottom").setTicks([list(enumerate(kinds))])
            top = max(counts) * 1.15
            self.pareto.setYRange(0, top, padding=0)
            self.pareto.getAxis("right").setTicks(
                [[(top * pct / 100, str(pct)) for pct in range(0, 101, 25)]]
            )
            self.pareto.plot(
                x,
                top * np.asarray(cumulative) / 100,
                pen=pg.mkPen("#f0a020", width=2),
                symbol="o",
                symbolSize=6,
                symbolBrush="#f0a020",
                symbolPen=None,
            )

        if data.trend:
            starts, _, passed, failed, reviewed = zip(*data.trend, strict=True)
            if data.bucket == "shift":
                x = np.arange(len(starts))
                labels = [
                    f"{start:%m-%d} · {code}" for start, code in zip(starts, data.shift_codes, strict=True)
                ]
            else:
                bucket_seconds = 86400 if data.bucket == "day" else 3600
                x = np.asarray([start.timestamp() for start in starts]) / bucket_seconds
                pattern = "%m-%d" if data.bucket == "day" else "%m-%d %H:%M"
                labels = [start.strftime(pattern) for start in starts]
            bottom = np.zeros(len(x))
            width = 0.72
            for verdict, counts in zip(_VERDICTS, (passed, failed, reviewed), strict=True):
                self.trend.addItem(
                    pg.BarGraphItem(
                        x=x, y0=bottom, height=counts, width=width, brush=VERDICT_HEX[verdict], pen=None
                    )
                )
                bottom += counts
            if len(x) == 1:
                self.trend.setXRange(x[0] - 1, x[0] + 1, padding=0)
            step = max(1, (len(starts) + 3) // 4)
            self.trend.getAxis("bottom").setTicks([[(x[i], labels[i]) for i in range(0, len(starts), step)]])

        if data.histogram is not None:
            counts, edges = data.histogram
            self.histogram.addItem(
                pg.BarGraphItem(
                    x0=edges[:-1],
                    x1=edges[1:],
                    height=counts,
                    brush="#3d86d6",
                    pen=pg.mkPen("#1d4b79"),
                )
            )
        totals = (data.summary.pass_count, data.summary.fail_count, data.summary.review_count)
        for x, (verdict, total) in enumerate(zip(_VERDICTS, totals, strict=True)):
            self.split.addItem(
                pg.BarGraphItem(x=[x], height=[total], width=0.6, brush=VERDICT_HEX[verdict], pen=None)
            )
        self.split.getAxis("bottom").setTicks(
            [[(i, tr(f"verdict.{key}")) for i, key in enumerate(_VERDICTS)]]
        )

    def _export(self) -> None:
        if self.tasks.active("export"):
            return
        try:
            filters = self.filters.value()
        except ValueError as error:
            self._error(error)
            return
        name, _ = QFileDialog.getSaveFileName(self, tr("analytics.export"), "quality.xlsx", "Excel (*.xlsx)")
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(".xlsx")
        kpi = self.ctx.kpi
        self.status.setText(tr("data.exporting"))

        def write() -> Path:
            export_excel((), kpi.summary(filters), kpi.pareto(filters), path)
            return path

        self.tasks.run("export", write, lambda saved: self.status.setText(tr("data.exported", path=saved)))

    def _error(self, error: Exception) -> None:
        self.status.setText(tr("data.error", detail=error))
