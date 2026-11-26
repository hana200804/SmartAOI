"""Recipe editing, activation, and archived versions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
from pydantic import ValidationError
from PySide6.QtCore import QModelIndex, QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.widgets.data_forms import Fields, validation_text
from app.gui.widgets.data_roi import RoiEditor
from app.gui.widgets.data_views import DataTable, Tasks, load_first_image, local_time, text_label
from app.gui.widgets.image_viewer import ImageViewer
from app.services.app_context import AppContext
from core.recipe import Recipe
from core.recipe_manager import validate_paths

register(
    {
        "recipes.list": ("Công thức", "Recipes"),
        "recipes.form": ("Cấu hình", "Configuration"),
        "recipes.rois": ("Vùng kiểm tra (ROI)", "Inspection regions (ROI)"),
        "recipes.history": ("Lịch sử phiên bản", "Version history"),
        "recipes.inspector": ("Bộ kiểm tra", "Inspectors"),
        "recipes.decision": ("Quy tắc kết luận", "Decision rules"),
        "recipes.name": ("Tên", "Name"),
        "recipes.description": ("Mô tả", "Description"),
        "recipes.version": ("Phiên bản", "Version"),
        "recipes.alignment": ("Căn chỉnh", "Alignment"),
        "recipes.none": ("Không căn chỉnh", "No alignment"),
        "recipes.orb": ("ORB", "ORB"),
        "recipes.akaze": ("AKAZE", "AKAZE"),
        "recipes.ecc": ("ECC", "ECC"),
        "recipes.golden_image": ("Đường dẫn ảnh mẫu", "Golden image path"),
        "recipes.golden_library": ("Thư viện ảnh mẫu", "Golden image library"),
        "recipes.golden": ("So sánh ảnh mẫu", "Golden comparison"),
        "recipes.detector": ("Phát hiện có giám sát", "Supervised detector"),
        "recipes.detector_model": ("Đường dẫn model phát hiện", "Detector model path"),
        "recipes.detector_conf": ("Độ tin cậy bộ phát hiện", "Detector confidence"),
        "recipes.detector_tile": ("Kích thước ô phát hiện (px)", "Detector tile size (px)"),
        "recipes.anomaly": ("Phát hiện bất thường", "Anomaly detection"),
        "recipes.anomaly_model": ("Đường dẫn model bất thường", "Anomaly model path"),
        "recipes.ocr": ("Đọc ký tự (OCR)", "Read characters (OCR)"),
        "recipes.ocr_roi": ("Tên vùng OCR", "OCR region name"),
        "recipes.ignore_below": ("Bỏ qua dưới độ tin cậy", "Ignore below confidence"),
        "recipes.fail_confidence": ("Ngưỡng xác nhận lỗi", "Confirmed defect threshold"),
        "recipes.anomaly_review_threshold": ("Ngưỡng bất thường cần xem lại", "Anomaly review threshold"),
        "recipes.anomaly_fail_threshold": ("Ngưỡng lỗi bất thường", "Anomaly fail threshold"),
        "recipes.critical_defect_types": (
            "Loại lỗi nghiêm trọng (phẩy)",
            "Critical defect types (comma-separated)",
        ),
        "recipes.max_defect_count": ("Số lỗi cho phép", "Allowed defect count"),
        "recipes.max_defect_area_px": ("Diện tích lỗi tối đa (px²)", "Maximum defect area (px²)"),
        "recipes.per_type": ("Quy tắc theo loại (JSON)", "Per-type rules (JSON)"),
        "recipes.require_serial": ("Bắt buộc có sê-ri", "Require serial number"),
        "recipes.on_system_error": ("Khi lỗi hệ thống", "On system error"),
        "recipes.on_missing_inspector": ("Khi thiếu bộ kiểm tra", "On missing inspector"),
        "recipes.patch": ("Tăng bản vá", "Bump patch"),
        "recipes.minor": ("Tăng bản phụ", "Bump minor"),
        "recipes.activate": ("Kích hoạt", "Activate"),
        "recipes.activate_tip": ("Kích hoạt phiên bản đã lưu.", "Activate the saved version."),
        "recipes.active": ("Đang hoạt động: {name} v{version}", "Active: {name} v{version}"),
        "recipes.saving": ("Đang lưu công thức…", "Saving recipe…"),
        "recipes.saved": ("Đã lưu phiên bản {version}.", "Saved version {version}."),
        "recipes.activating": ("Đang nạp công thức…", "Loading recipe…"),
        "recipes.missing_golden": ("Chưa có ảnh mẫu khả dụng.", "No golden image available."),
        "recipes.golden_preview": ("Ảnh mẫu", "Golden image"),
        "recipes.missing_path": ("{field} không tìm thấy tệp {path}", "{field} is missing the file {path}"),
        "recipes.missing_directory": (
            "{field} không tìm thấy thư mục {path}",
            "{field} is missing the directory {path}",
        ),
        "recipes.invalid_json": (
            "Quy tắc theo loại cần một đối tượng JSON hợp lệ.",
            "Per-type rules require a valid JSON object.",
        ),
        "recipes.invalid_roi": (
            "Kiểm tra lỗi ở thẻ vùng kiểm tra.",
            "Check the errors on the inspection regions tab.",
        ),
        "recipes.load_error": ("Không tải được công thức: {detail}", "Could not load recipe: {detail}"),
        "recipes.confidence_order": (
            "Ngưỡng bỏ qua phải thấp hơn hoặc bằng ngưỡng xác nhận lỗi.",
            "Ignore threshold must be at or below the confirmed defect threshold.",
        ),
        "recipes.anomaly_order": (
            "Ngưỡng xem lại phải thấp hơn hoặc bằng ngưỡng lỗi.",
            "Review threshold must be at or below the fail threshold.",
        ),
    }
)

_RECIPE = {
    "name": "readonly",
    "description": "text",
    "alignment": {value: f"recipes.{value}" for value in ("none", "orb", "akaze", "ecc")},
    "golden_image": "optional",
    "golden_library": "optional",
}
_INSPECTORS = {
    "golden": "bool",
    "detector": "bool",
    "detector_model": "optional",
    "detector_conf": "text",
    "detector_tile": "optional",
    "anomaly": "bool",
    "anomaly_model": "optional",
    "ocr": "bool",
    "ocr_roi": "optional",
}
_ON_ERROR = {"FAIL": "verdict.FAIL", "REVIEW": "verdict.REVIEW"}
_RULES = {
    "ignore_below": "text",
    "fail_confidence": "text",
    "anomaly_review_threshold": "text",
    "anomaly_fail_threshold": "text",
    "critical_defect_types": "text",
    "max_defect_count": "text",
    "max_defect_area_px": "optional",
    "per_type": "text",
    "require_serial": "bool",
    "on_system_error": _ON_ERROR,
    "on_missing_inspector": _ON_ERROR,
}
_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass
class _RecipeView:
    recipe: Recipe
    image: np.ndarray | None
    warnings: list[str]
    archive: list[tuple[Path, datetime]]


def _read_view(ctx: AppContext, recipe: Recipe) -> _RecipeView:
    image = load_first_image(ctx.root, (recipe.golden_image,))
    if image is None and recipe.golden_library:
        directory = ctx.root / recipe.golden_library
        if directory.is_dir():
            candidates = sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
            )
            image = load_first_image(ctx.root, candidates[:1])
    folder = ctx.recipes.recipes_dir / ".history" / recipe.name
    archive = [(item, datetime.fromtimestamp(item.stat().st_mtime, UTC)) for item in folder.glob("*.yaml")]
    archive.sort(key=lambda entry: (entry[1], entry[0].stem), reverse=True)
    return _RecipeView(recipe, image, validate_paths(recipe, ctx.root), archive)


class RecipesPage(BasePage):
    nav_key = "nav.recipes"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self.recipe: Recipe | None = None
        self.active = ctx.recipe
        self.archive: list[tuple[Path, datetime]] = []
        self.path_warnings: list[str] = []
        self.activating: str | None = None
        self.bridge_busy = False

        layout = QVBoxLayout(self)
        content = QHBoxLayout()
        sidebar = QVBoxLayout()
        self.list_label = QLabel()
        self.recipe_list = QListWidget()
        self.recipe_list.setMaximumWidth(210)
        sidebar.addWidget(self.list_label)
        sidebar.addWidget(self.recipe_list, 1)
        content.addLayout(sidebar)

        area = QVBoxLayout()
        self.heading = text_label()
        self.heading.setStyleSheet("font-weight: 600; font-size: 15px")
        area.addWidget(self.heading)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.tabs = QTabWidget()
        split.addWidget(self.tabs)
        self.general = Fields("recipes", _RECIPE)
        self.inspectors = Fields("recipes", _INSPECTORS)
        self.rules = Fields("recipes", _RULES)
        form = QScrollArea(widgetResizable=True)
        body = QWidget()
        form.setWidget(body)
        fields = QVBoxLayout(body)
        fields.addWidget(self.general)
        self.groups = {}
        for name, widget in (("inspector", self.inspectors), ("decision", self.rules)):
            group = self.groups[name] = QGroupBox()
            QVBoxLayout(group).addWidget(widget)
            fields.addWidget(group)
        fields.addStretch()
        self.tabs.addTab(form, "")

        self.viewer = ImageViewer()
        self.roi = RoiEditor(self.viewer)
        self.tabs.addTab(self.roi, "")
        history = QWidget()
        history_layout = QVBoxLayout(history)
        self.history_table = DataTable(("recipes.version", "data.time"), stretch=0)
        self.history_hint = text_label()
        self.archive_view = QPlainTextEdit(readOnly=True)
        history_layout.addWidget(self.history_hint)
        history_layout.addWidget(self.history_table, 1)
        history_layout.addWidget(self.archive_view, 2)
        self.tabs.addTab(history, "")

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.image_label = QLabel()
        self.image_hint = text_label()
        preview_layout.addWidget(self.image_label)
        preview_layout.addWidget(self.image_hint)
        preview_layout.addWidget(self.viewer, 1)
        split.addWidget(preview)
        split.setSizes([400, 460])
        area.addWidget(split, 1)

        controls = QHBoxLayout()
        self.active_label = text_label()
        self.activation, self.save_button = QPushButton(), QPushButton()
        self.bump = QComboBox()
        self.bump.addItem("", "patch")
        self.bump.addItem("", "minor")
        controls.addWidget(self.active_label, 1)
        for widget in (self.activation, self.bump, self.save_button):
            controls.addWidget(widget)
        area.addLayout(controls)
        self.warnings = text_label()
        self.warnings.setStyleSheet("color: #f0a020")
        self.status = text_label()
        area.addWidget(self.warnings)
        area.addWidget(self.status)
        content.addLayout(area, 1)
        layout.addLayout(content, 1)

        self.tasks = Tasks(self, self._error)
        self.recipe_list.currentTextChanged.connect(self._select)
        self.tabs.currentChanged.connect(self._change_tab)
        self.history_table.selectionModel().currentRowChanged.connect(self._select_archive)
        self.save_button.clicked.connect(self.save)
        self.activation.clicked.connect(self._activate)
        bridge.recipe_changed.connect(self._activated)
        bridge.recipe_failed.connect(self._activation_error)
        bridge.busy_changed.connect(self._busy)
        self.retranslate()
        self._clear_recipe()

    def retranslate(self) -> None:
        for widget in (self.general, self.inspectors, self.rules, self.roi, self.history_table):
            widget.retranslate()
        for name, group in self.groups.items():
            group.setTitle(tr(f"recipes.{name}"))
        for index, name in enumerate(("form", "rois", "history")):
            self.tabs.setTabText(index, tr(f"recipes.{name}"))
        self.list_label.setText(tr("recipes.list"))
        self.image_label.setText(tr("recipes.golden_preview"))
        self.image_hint.setText(tr("recipes.missing_golden"))
        self.history_hint.setText(tr("data.empty"))
        self.activation.setText(tr("recipes.activate"))
        self.activation.setToolTip(tr("recipes.activate_tip"))
        self.save_button.setText(tr("data.save"))
        for index, value in enumerate(("patch", "minor")):
            self.bump.setItemText(index, tr(f"recipes.{value}"))
        self._render_active()
        self._render_warnings()

    def on_show(self) -> None:
        if not self.tasks.active("list") and not self.tasks.active("save"):
            self.tasks.run("list", self.ctx.recipes.list, self._apply_list)

    def _apply_list(self, names: list[str]) -> None:
        item = self.recipe_list.currentItem()
        current = item.text() if item else None
        target = current or (self.active.name if self.active else self.ctx.config.active_recipe)
        with QSignalBlocker(self.recipe_list):
            self.recipe_list.clear()
            self.recipe_list.addItems(names)
            index = names.index(target) if target in names else 0
            if names:
                self.recipe_list.setCurrentRow(index)
        if not names:
            self._clear_recipe()
            self.status.setText(tr("data.empty"))
        elif names[index] != current or self.recipe is None:
            self._select(names[index])

    def _clear_recipe(self) -> None:
        self.recipe = None
        self.path_warnings = []
        self.archive = []
        self.tasks.invalidate("archive")
        self.history_table.set_rows(())
        self.archive_view.clear()
        self.history_hint.show()
        self.heading.clear()
        self.roi.set_recipe([])
        self.roi.set_image(None)
        self.viewer.set_image(None)
        self.image_hint.show()
        self._render_warnings()
        self._render_buttons()

    def _select(self, name: str) -> None:
        if not name:
            return
        self._clear_recipe()
        self.status.setText(tr("data.loading"))
        ctx = self.ctx
        self.tasks.run("recipe", lambda: _read_view(ctx, ctx.recipes.load(name)), self._loaded)

    def _loaded(self, view: _RecipeView) -> None:
        self.status.clear()
        self._show_view(view)

    def _show_view(self, view: _RecipeView) -> None:
        recipe = self.recipe = view.recipe
        self.heading.setText(f"{recipe.name} · v{recipe.version}")
        self.general.fill(recipe.model_dump())
        self.inspectors.fill(recipe.inspectors.model_dump())
        rules = recipe.rules.model_dump(exclude_none=True)
        rules["critical_defect_types"] = ", ".join(recipe.rules.critical_defect_types)
        rules["per_type"] = json.dumps(rules["per_type"], ensure_ascii=False)
        self.rules.fill(rules)
        self.roi.set_recipe(recipe.rois)
        self.roi.set_image(view.image)
        self.viewer.set_image(view.image)
        self.image_hint.setVisible(view.image is None)
        self.path_warnings = view.warnings
        self._render_warnings()
        self.archive = view.archive
        self.tasks.invalidate("archive")
        self.archive_view.clear()
        self.history_hint.setVisible(not self.archive)
        self.history_table.set_rows(
            (path.stem, local_time(date, self.ctx.config.factory_zone)) for path, date in self.archive
        )
        if self.archive and self.tabs.currentIndex() == 2:
            self.history_table.selectRow(0)
        self._render_buttons()

    def _render_warnings(self) -> None:
        warnings = []
        for warning in self.path_warnings:
            field, _, details = warning.partition(": expected ")
            kind, _, path = details.partition(" at ")
            key = "missing_directory" if kind == "directory" else "missing_path"
            warnings.append(tr(f"recipes.{key}", field=tr(f"recipes.{field}"), path=path))
        self.warnings.setText("\n".join(warnings))
        self.warnings.setVisible(bool(warnings))

    def _select_archive(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if current.isValid():
            path = self.archive[current.row()][0]
            self.tasks.run(
                "archive", lambda: path.read_text(encoding="utf-8"), self.archive_view.setPlainText
            )

    def _change_tab(self, index: int) -> None:
        if index != 1:
            self.roi.draw_button.setChecked(False)
        if index == 2 and self.archive and not self.history_table.currentIndex().isValid():
            self.history_table.selectRow(0)

    def save(self) -> None:
        recipe = self.recipe
        if recipe is None or self.tasks.active("save"):
            return
        if not self.roi.flush():
            self.tabs.setCurrentIndex(1)
            self.status.setText(tr("recipes.invalid_roi"))
            return
        rules = self.rules.values()
        try:
            rules["per_type"] = json.loads(rules["per_type"])
        except json.JSONDecodeError:
            self.status.setText(tr("recipes.invalid_json"))
            return
        if not isinstance(rules["per_type"], dict):
            self.status.setText(tr("recipes.invalid_json"))
            return
        rules["critical_defect_types"] = [
            part.strip() for part in rules["critical_defect_types"].split(",") if part.strip()
        ]
        data = recipe.model_dump()
        data["rules"].update(rules)
        data.update(**self.general.values(), inspectors=self.inspectors.values(), rois=self.roi.rois)
        try:
            candidate = Recipe.model_validate(data)
        except ValidationError as error:
            labels = {name: f"recipes.{name}" for name in (*_RECIPE, *_INSPECTORS, *_RULES)}
            labels.update(inspectors="recipes.inspector", rules="recipes.decision")
            messages = {
                "ignore_below must be <= fail_confidence": "recipes.confidence_order",
                "anomaly_review_threshold must be <= anomaly_fail_threshold": "recipes.anomaly_order",
            }
            self.status.setText(validation_text(error, labels, messages))
            return
        bump = cast(Literal["patch", "minor"], self.bump.currentData())
        ctx = self.ctx
        self.status.setText(tr("recipes.saving"))

        def persist() -> _RecipeView:
            saved = ctx.recipes.save(candidate, actor=ctx.operator, bump=bump)
            return _read_view(ctx, saved)

        self.tasks.run("save", persist, self._saved)
        self._render_buttons()

    def _saved(self, view: _RecipeView) -> None:
        self._show_view(view)
        self.status.setText(tr("recipes.saved", version=view.recipe.version))

    def _activate(self) -> None:
        if self.recipe and not self.bridge_busy and not self.tasks.active("save"):
            self.activating = self.recipe.name
            self.status.setText(tr("recipes.activating"))
            self.bridge.load_recipe_async(self.activating)

    def _activated(self, recipe: Recipe) -> None:
        self.active = recipe
        if self.activating == recipe.name:
            self.activating = None
            self.status.setText(tr("recipes.active", name=recipe.name, version=recipe.version))
        self._render_active()

    def _activation_error(self, detail: str) -> None:
        if self.activating:
            self.activating = None
            self.status.setText(tr("recipes.load_error", detail=detail))

    def _render_active(self) -> None:
        self.active_label.setText(
            tr("recipes.active", name=self.active.name, version=self.active.version) if self.active else ""
        )

    def _busy(self, busy: bool) -> None:
        self.bridge_busy = busy
        self._render_buttons()

    def _render_buttons(self) -> None:
        saving = self.tasks.active("save")
        enabled = self.recipe is not None and not saving
        self.recipe_list.setEnabled(not saving)
        for widget in (self.tabs, self.bump, self.save_button):
            widget.setEnabled(enabled)
        self.activation.setEnabled(enabled and not self.bridge_busy)

    def _error(self, error: Exception) -> None:
        self.status.setText(tr("data.error", detail=error))
        self._render_buttons()
