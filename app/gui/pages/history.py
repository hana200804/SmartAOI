"""Inspection history, traceability and operator review."""

from __future__ import annotations

from datetime import tzinfo
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QModelIndex, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.data_views import (
    DataTable,
    HistoryFilters,
    Tasks,
    duration,
    filtered_rows,
    load_first_image,
    local_time,
    text_label,
)
from app.gui.widgets.image_viewer import ImageViewer
from app.services.app_context import AppContext
from core.errors import ErrorCode
from core.models import Defect, DefectSource, Verdict
from database.export import export_csv, export_excel
from database.repository import InspectionRow, ReviewRow

register(
    {
        "history.previous": ("Trang trước", "Previous"),
        "history.next": ("Trang sau", "Next"),
        "history.page": ("Trang {page}/{pages} · {count} lượt", "Page {page}/{pages} · {count} inspections"),
        "history.csv": ("Xuất CSV", "Export CSV"),
        "history.excel": ("Xuất Excel", "Export Excel"),
        "history.image": ("Ảnh kiểm tra", "Inspection image"),
        "history.no_image": ("Ảnh không được lưu.", "Image not stored."),
        "history.details": ("Chi tiết", "Details"),
        "history.select": ("Chọn một lượt kiểm tra.", "Select an inspection."),
        "history.trace": ("Mọi lượt kiểm tra của sê-ri này", "All inspections of this serial"),
        "history.trace_title": ("Lịch sử sê-ri {serial}", "Serial history for {serial}"),
        "history.trace_open": ("Mở lượt đã chọn", "Open selected inspection"),
        "history.recipe": ("Công thức", "Recipe"),
        "history.hash": ("Mã băm cấu hình", "Configuration hash"),
        "history.models": ("Phiên bản model", "Model versions"),
        "history.timings": ("Thời gian từng bộ kiểm tra", "Inspector timings"),
        "history.reasons": ("Lý do", "Reasons"),
        "history.defects": ("Danh sách lỗi", "Defect list"),
        "history.reviews": ("Xét duyệt của người vận hành", "Operator reviews"),
        "history.review_submit": ("Lưu xét duyệt", "Save review"),
        "history.review_saved": ("Đã lưu xét duyệt.", "Review saved."),
        "history.review_prompt": ("Chọn kết luận của người vận hành", "Select operator verdict"),
        "history.review_failure": (
            "Lỗi hệ thống cần xử lý trước khi có thể kết luận ĐẠT.",
            "Resolve the system error before assigning PASS.",
        ),
        "history.review_comment": ("Nhận xét", "Comment"),
        "history.error_code": ("Mã lỗi", "Error code"),
    }
)

_PAGE_SIZE = 100
_HEADERS = ("data.time", "data.serial", "data.verdict", "data.defects", "data.duration", "data.mode")


def _cells(row: InspectionRow, zone: tzinfo) -> tuple[str, str, Verdict, int, str, str]:
    return (
        local_time(row.started_at, zone),
        row.serial_number or "—",
        row.verdict,
        row.defect_count,
        duration(row.total_ms),
        tr("data.simulated" if row.simulated else "data.real"),
    )


class HistoryPage(BasePage):
    nav_key = "nav.history"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self.rows: list[InspectionRow] = []
        self.selected: InspectionRow | None = None
        self.reviews: list[ReviewRow] = []
        self.image_state = "history.select"
        self.page = self.count = 0

        layout = QVBoxLayout(self)
        self.filters = HistoryFilters(ctx.config)
        layout.addWidget(self.filters)

        controls = QHBoxLayout()
        self.previous, self.next, self.refresh_button = (QPushButton() for _ in range(3))
        self.csv, self.excel, self.page_label = QPushButton(), QPushButton(), QLabel()
        for control in (self.previous, self.next, self.page_label):
            controls.addWidget(control)
        controls.addStretch()
        for control in (self.refresh_button, self.csv, self.excel):
            controls.addWidget(control)
        layout.addLayout(controls)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = DataTable(_HEADERS, stretch=1)
        split.addWidget(self.table)
        right = QWidget()
        detail = QVBoxLayout(right)
        detail.setContentsMargins(0, 0, 0, 0)
        self.heading = text_label()
        detail.addWidget(self.heading)
        self.tabs = QTabWidget()
        image_tab = QWidget()
        images = QVBoxLayout(image_tab)
        self.image_hint = text_label()
        self.viewer = ImageViewer()
        self.viewer.setMinimumHeight(200)
        images.addWidget(self.image_hint)
        images.addWidget(self.viewer, 1)
        self.tabs.addTab(image_tab, "")
        self.metadata = QPlainTextEdit(readOnly=True)
        self.tabs.addTab(self.metadata, "")
        detail.addWidget(self.tabs, 1)
        self.trace_button = QPushButton()
        detail.addWidget(self.trace_button)
        self.review_box = QWidget()
        review = QHBoxLayout(self.review_box)
        review.setContentsMargins(0, 0, 0, 0)
        self.review_verdict = QComboBox()
        self.review_verdict.addItem("", None)
        for verdict in (Verdict.PASS, Verdict.FAIL):
            self.review_verdict.addItem("", verdict)
            self.review_verdict.setItemData(
                self.review_verdict.count() - 1,
                QColor(VERDICT_HEX[verdict.value]),
                Qt.ItemDataRole.ForegroundRole,
            )
        self.comment = QLineEdit()
        self.submit_review = QPushButton()
        for widget in (self.review_verdict, self.comment, self.submit_review):
            review.addWidget(widget, int(widget is self.comment))
        detail.addWidget(self.review_box)
        split.addWidget(right)
        split.setSizes([660, 555])
        layout.addWidget(split, 1)
        self.status = text_label()
        layout.addWidget(self.status)

        self.tasks = Tasks(self, self._error)
        self.timer = QTimer(self, interval=250, singleShot=True)
        self.timer.timeout.connect(self.refresh)
        self.filters.changed.connect(self._filters_changed)
        self.refresh_button.clicked.connect(self.refresh)
        self.previous.clicked.connect(partial(self._move, -1))
        self.next.clicked.connect(partial(self._move, 1))
        self.csv.clicked.connect(partial(self._export, ".csv"))
        self.excel.clicked.connect(partial(self._export, ".xlsx"))
        self.table.selectionModel().currentRowChanged.connect(self._select_row)
        self.trace_button.clicked.connect(self._trace)
        self.submit_review.clicked.connect(self.save_review)
        self.retranslate()

    def retranslate(self) -> None:
        self.filters.retranslate()
        for button, key in (
            (self.previous, "history.previous"),
            (self.next, "history.next"),
            (self.refresh_button, "data.refresh"),
            (self.csv, "history.csv"),
            (self.excel, "history.excel"),
            (self.trace_button, "history.trace"),
            (self.submit_review, "history.review_submit"),
        ):
            button.setText(tr(key))
        self.comment.setPlaceholderText(tr("history.review_comment"))
        self.review_verdict.setItemText(0, tr("history.review_prompt"))
        for index, verdict in enumerate((Verdict.PASS, Verdict.FAIL), start=1):
            self.review_verdict.setItemText(index, tr(f"verdict.{verdict.value}"))
        self.tabs.setTabText(0, tr("history.image"))
        self.tabs.setTabText(1, tr("history.details"))
        self.table.retranslate()
        self._render_page()
        self._render_detail()
        if not self.count and not self.tasks.active("rows"):
            self.status.setText(tr("data.empty"))

    def on_show(self) -> None:
        self.refresh()

    def _filters_changed(self) -> None:
        self.page = 0
        self.tasks.invalidate("rows")
        self.timer.start()

    def _move(self, step: int) -> None:
        self.page += step
        self.refresh()

    def refresh(self) -> None:
        self.timer.stop()
        try:
            filters = self.filters.value()
        except ValueError as error:
            self._error(error)
            return
        page, repo = self.page, self.ctx.repository
        self.status.setText(tr("data.loading"))

        def load() -> tuple[int, int, list[InspectionRow]]:
            count = repo.count(filters)
            offset_page = max(0, min(page, (count - 1) // _PAGE_SIZE))
            return offset_page, count, repo.query(filters, limit=_PAGE_SIZE, offset=offset_page * _PAGE_SIZE)

        self.tasks.run("rows", load, self._apply_page)

    def _apply_page(self, page: tuple[int, int, list[InspectionRow]]) -> None:
        self.page, self.count, self.rows = page
        self._render_page(choose=True)
        self.status.setText("" if self.rows else tr("data.empty"))

    def _render_page(self, *, choose: bool = False) -> None:
        selected = self.selected.inspection_id if self.selected else None
        index = next((i for i, row in enumerate(self.rows) if row.inspection_id == selected), 0)
        with QSignalBlocker(self.table.selectionModel()):
            self.table.set_rows(_cells(row, self.filters.zone) for row in self.rows)
            if self.rows:
                self.table.selectRow(index)
        if choose:
            self._show_row(self.rows[index] if self.rows else None)
        pages = max(1, (self.count + _PAGE_SIZE - 1) // _PAGE_SIZE)
        self.previous.setEnabled(self.page > 0)
        self.next.setEnabled(self.page + 1 < pages)
        self.page_label.setText(tr("history.page", page=self.page + 1, pages=pages, count=self.count))

    def _select_row(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            self._show_row(self.rows[current.row()])

    def _show_row(self, row: InspectionRow | None) -> None:
        self.selected, self.reviews = row, []
        self.comment.clear()
        self.review_verdict.setCurrentIndex(0)
        self.tasks.invalidate("detail")
        self.viewer.set_defects([])
        self.viewer.set_image(None)
        self.image_state = "data.loading" if row else "history.select"
        self._render_detail()
        if row is None:
            return
        repo, root = self.ctx.repository, self.ctx.root

        def load() -> tuple[np.ndarray | None, bool, list[ReviewRow]]:
            image = load_first_image(root, (row.result_image_path,))
            raw = image is None
            if raw:
                image = load_first_image(root, (row.image_path,))
            reviews = repo.reviews(row.inspection_id) if row.verdict == Verdict.REVIEW else []
            return image, raw, reviews

        self.tasks.run("detail", load, self._apply_detail)

    def _apply_detail(self, data: tuple[np.ndarray | None, bool, list[ReviewRow]]) -> None:
        image, raw, self.reviews = data
        self.image_state = "" if image is not None else "history.no_image"
        self.viewer.set_image(image)
        if raw and image is not None and self.selected:
            self.viewer.set_defects(
                [defect for defect in self.selected.defects if isinstance(defect, Defect)]
            )
        self._render_detail()

    def _render_detail(self) -> None:
        row = self.selected
        self.image_hint.setVisible(bool(self.image_state))
        self.image_hint.setText(tr(self.image_state) if self.image_state else "")
        self.viewer.setVisible(not self.image_state)
        self.trace_button.setEnabled(bool(row and row.serial_number))
        self.review_box.setVisible(bool(row and row.verdict == Verdict.REVIEW))
        self.submit_review.setEnabled(not self.tasks.active("review") and self.image_state != "data.loading")
        if row is None:
            self.heading.clear()
            self.metadata.clear()
            return
        allowed = self._pass_allowed(row)
        allow_item = self.review_verdict.model().item(1)
        allow_item.setEnabled(allowed)
        allow_item.setToolTip("" if allowed else tr("history.review_failure"))
        verdict = tr(f"verdict.{row.verdict.value}")
        self.heading.setStyleSheet(f"font-weight: 600; color: {VERDICT_HEX[row.verdict.value]}")
        self.heading.setText(f"{row.serial_number or row.inspection_id}  ·  {verdict}")
        models = ", ".join(f"{name} {version}" for name, version in row.model_versions.items())
        timings = ", ".join(f"{name} {duration(ms)}" for name, ms in row.inspector_timings.items())
        items = [
            f"{tr('history.recipe')}  {row.recipe_name} v{row.recipe_version}",
            f"{tr('history.hash')}  {row.config_hash or '—'}",
            f"{tr('history.models')}  {models or '—'}",
            f"{tr('history.timings')}  {timings or '—'}",
            f"{tr('data.duration')}  {duration(row.total_ms)}",
        ]
        if row.error_code:
            items.append(f"{tr('history.error_code')}  {row.error_code}")
        items.extend(("", tr("history.reasons"), *(row.reasons or ["—"]), "", tr("history.defects")))
        for defect in row.defects:
            confidence = "—" if defect.confidence is None else f"{defect.confidence:.0%}"
            items.append(
                f"{defect.defect_type} · {confidence} · {defect.source.value} · "
                f"{defect.effective_area} px² · {defect.roi_name or '—'}"
            )
        if not row.defects:
            items.append("—")
        if row.verdict == Verdict.REVIEW:
            items.extend(("", tr("history.reviews")))
            items.extend(
                f"{local_time(review.ts, self.filters.zone)} · {review.operator} · "
                f"{tr(f'verdict.{review.final_verdict.value}')} · {review.comment}"
                for review in self.reviews
            )
        self.metadata.setPlainText("\n".join(items))

    def _trace(self) -> None:
        if self.selected and (serial := self.selected.serial_number):
            repo = self.ctx.repository
            self.tasks.run("trace", lambda: repo.by_serial(serial), partial(self._show_trace, serial))

    def _show_trace(self, serial: str, rows: list[InspectionRow]) -> None:
        if not self.selected or self.selected.serial_number != serial:
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(tr("history.trace_title", serial=serial))
        dialog.resize(760, 350)
        layout = QVBoxLayout(dialog)
        table = DataTable(_HEADERS, stretch=1)
        table.set_rows(_cells(row, self.filters.zone) for row in rows)
        layout.addWidget(table)
        button = QPushButton(tr("history.trace_open"), enabled=bool(rows))
        layout.addWidget(button)

        def open_row() -> None:
            index = table.currentIndex()
            if index.isValid():
                selected = rows[index.row()]
                with QSignalBlocker(self.table.selectionModel()):
                    self.table.clearSelection()
                    for position, row in enumerate(self.rows):
                        if row.inspection_id == selected.inspection_id:
                            self.table.selectRow(position)
                            break
                self._show_row(selected)
                dialog.accept()

        button.clicked.connect(open_row)
        table.doubleClicked.connect(open_row)
        if rows:
            table.selectRow(0)
        dialog.open()

    @staticmethod
    def _pass_allowed(row: InspectionRow) -> bool:
        return row.error_code in {ErrorCode.NONE, ErrorCode.SERIAL_NOT_READ} and all(
            defect.source != DefectSource.SYSTEM for defect in row.defects
        )

    def save_review(self) -> None:
        row, verdict = self.selected, self.review_verdict.currentData()
        if (
            not row
            or row.verdict != Verdict.REVIEW
            or not verdict
            or self.tasks.active("review")
            or self.tasks.active("detail")
        ):
            return
        if Verdict(verdict) == Verdict.PASS and not self._pass_allowed(row):
            self.status.setText(tr("history.review_failure"))
            return
        operator, comment, repo = self.ctx.operator, self.comment.text().strip(), self.ctx.repository
        self.submit_review.setEnabled(False)

        def save() -> list[ReviewRow]:
            repo.add_review(row.inspection_id, operator, Verdict(verdict), comment)
            return repo.reviews(row.inspection_id)

        def saved(reviews: list[ReviewRow]) -> None:
            if self.selected and self.selected.inspection_id == row.inspection_id:
                self.reviews = reviews
                self.comment.clear()
                self.review_verdict.setCurrentIndex(0)
            self.status.setText(tr("history.review_saved"))
            self._render_detail()

        self.tasks.run("review", save, saved)

    def _export(self, suffix: str) -> None:
        if self.tasks.active("export"):
            return
        try:
            filters = self.filters.value()
        except ValueError as error:
            self._error(error)
            return
        title, pattern = (
            ("history.csv", "CSV (*.csv)") if suffix == ".csv" else ("history.excel", "Excel (*.xlsx)")
        )
        name, _ = QFileDialog.getSaveFileName(self, tr(title), f"history{suffix}", pattern)
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(suffix)
        repo, kpi = self.ctx.repository, self.ctx.kpi
        self.status.setText(tr("data.exporting"))

        def write() -> Path:
            rows = filtered_rows(repo, filters)
            if suffix == ".csv":
                export_csv(rows, path)
            else:
                export_excel(rows, kpi.summary(filters), kpi.pareto(filters), path)
            return path

        self.tasks.run("export", write, lambda saved: self.status.setText(tr("data.exported", path=saved)))

    def _error(self, error: Exception) -> None:
        self.status.setText(tr("data.error", detail=error))
        self.submit_review.setEnabled(not self.tasks.active("review"))
