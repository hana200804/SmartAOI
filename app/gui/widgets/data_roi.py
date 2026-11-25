"""Recipe region controls, backed by the shared image viewer's ROI mode."""

from __future__ import annotations

import numpy as np
from pydantic import ValidationError
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.gui.i18n import register, tr
from app.gui.widgets.data_forms import Fields, validation_text
from app.gui.widgets.data_views import text_label
from app.gui.widgets.image_viewer import ImageViewer
from core.recipe import ROI

register(
    {
        "recipes.roi_name": ("Tên vùng", "Region name"),
        "recipes.roi_select": ("Vùng đang chỉnh", "Selected region"),
        "recipes.roi_draw": ("Vẽ vùng mới", "Draw new region"),
        "recipes.roi_remove": ("Xóa vùng", "Delete region"),
        "recipes.roi_apply": ("Cập nhật vùng", "Update region"),
        "recipes.roi_empty": ("Chưa có vùng kiểm tra.", "No inspection regions yet."),
        "recipes.roi_guide": (
            "Kéo để vẽ một hình chữ nhật trên ảnh mẫu.",
            "Drag to draw a rectangle on the golden image.",
        ),
        "recipes.roi_bounds": ("Vị trí (x, y, rộng, cao)", "Bounds (x, y, width, height)"),
        "recipes.roi_unique": (
            "Tên vùng không được để trống hoặc trùng nhau.",
            "Region names must be nonempty and unique.",
        ),
        "recipes.diff_threshold": ("Ngưỡng chênh lệch", "Difference threshold"),
        "recipes.ssim_threshold": ("Ngưỡng SSIM", "SSIM threshold"),
        "recipes.min_defect_area_px": ("Diện tích lỗi tối thiểu (px²)", "Minimum defect area (px²)"),
        "recipes.edge_tolerance_px": ("Dung sai cạnh (px)", "Edge tolerance (px)"),
        "recipes.critical": ("Nghiêm trọng", "Critical"),
        "recipes.enabled": ("Bật vùng", "Region enabled"),
    }
)

_FIELDS = {
    "roi_name": "text",
    "diff_threshold": "text",
    "ssim_threshold": "text",
    "min_defect_area_px": "text",
    "edge_tolerance_px": "text",
    "critical": "bool",
    "enabled": "bool",
}


class RoiEditor(QWidget):
    def __init__(self, viewer: ImageViewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.rois: list[ROI] = []
        self.index = -1
        self.image_shape: tuple[int, int] | None = None
        self.draw_button = QPushButton(checkable=True)
        self.delete_button, self.apply_button = QPushButton(), QPushButton()
        self.selector_label, self.selector, self.bounds = QLabel(), QComboBox(), text_label()
        self.selector_label.setBuddy(self.selector)
        self.status = text_label()
        self.fields = Fields("recipes", _FIELDS)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        for widget in (self.selector_label, self.selector):
            controls.addWidget(widget, int(widget is self.selector))
        layout.addLayout(controls)
        buttons = QHBoxLayout()
        for button in (self.draw_button, self.delete_button, self.apply_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        for widget in (self.bounds, self.fields, self.status):
            layout.addWidget(widget)
        layout.addStretch()

        self.draw_button.toggled.connect(self._draw_mode)
        self.delete_button.clicked.connect(self._delete)
        self.apply_button.clicked.connect(self.flush)
        self.selector.currentIndexChanged.connect(self._select)
        self.viewer.roi_drawn.connect(self._add)
        self.retranslate()

    def set_recipe(self, rois: list[ROI]) -> None:
        self.draw_button.setChecked(False)
        self.rois = [roi.model_copy(deep=True) for roi in rois]
        self._populate(0 if self.rois else -1)

    def set_image(self, image: np.ndarray | None) -> None:
        self.image_shape = None if image is None else image.shape[:2]
        if image is None:
            self.draw_button.setChecked(False)
        self.draw_button.setEnabled(image is not None)

    def retranslate(self) -> None:
        self.fields.retranslate()
        for button, key in (
            (self.draw_button, "roi_draw"),
            (self.delete_button, "roi_remove"),
            (self.apply_button, "roi_apply"),
        ):
            button.setText(tr(f"recipes.{key}"))
        self.selector_label.setText(tr("recipes.roi_select"))
        self._show_bounds()
        if self.draw_button.isChecked():
            self.status.setText(tr("recipes.roi_guide"))

    def flush(self) -> bool:
        if self.index < 0:
            return True
        original = self.rois[self.index]
        data = original.model_dump()
        fields = self.fields.values()
        name = fields.pop("roi_name").strip()
        if not name or any(roi.name == name for i, roi in enumerate(self.rois) if i != self.index):
            self.status.setText(tr("recipes.roi_unique"))
            return False
        data.update(fields, name=name)
        try:
            updated = ROI.model_validate(data)
        except ValidationError as error:
            self.status.setText(validation_text(error, {name: f"recipes.{name}" for name in _FIELDS}, {}))
            return False
        self.rois[self.index] = updated
        self.selector.setItemText(self.index, updated.name)
        self.status.setText(tr("recipes.roi_guide") if self.draw_button.isChecked() else "")
        self._overlay()
        return True

    def _draw_mode(self, enabled: bool) -> None:
        self.viewer.set_roi_mode(enabled)
        self.status.setText(tr("recipes.roi_guide") if enabled else "")

    def _add(self, x: int, y: int, w: int, h: int) -> None:
        if self.image_shape is None or not self.flush():
            return
        height, width = self.image_shape
        left, top = max(0, x), max(0, y)
        w, h = min(width, x + w) - left, min(height, y + h) - top
        if w <= 0 or h <= 0:
            return
        names = {roi.name for roi in self.rois}
        number = 1
        while f"ROI-{number}" in names:
            number += 1
        self.rois.append(ROI(name=f"ROI-{number}", x=left, y=top, w=w, h=h))
        self.draw_button.setChecked(False)
        self._populate(len(self.rois) - 1)

    def _delete(self) -> None:
        if self.index >= 0:
            self.rois.pop(self.index)
            self._populate(min(self.index, len(self.rois) - 1))

    def _select(self, index: int) -> None:
        if self.flush():
            self.index = index
            self._show_fields()
        else:
            with QSignalBlocker(self.selector):
                self.selector.setCurrentIndex(self.index)

    def _populate(self, index: int) -> None:
        with QSignalBlocker(self.selector):
            self.selector.clear()
            self.selector.addItems([roi.name for roi in self.rois])
            self.selector.setCurrentIndex(index)
        self.index = index
        self._show_fields()
        self._overlay()
        self.status.clear()

    def _show_fields(self) -> None:
        enabled = self.index >= 0
        for widget in (self.fields, self.delete_button, self.apply_button):
            widget.setEnabled(enabled)
        if enabled:
            roi = self.rois[self.index]
            self.fields.fill({**roi.model_dump(), "roi_name": roi.name})
        else:
            self.fields.fill({})
        self._show_bounds()

    def _show_bounds(self) -> None:
        if self.index < 0:
            self.bounds.setText(tr("recipes.roi_empty"))
        else:
            roi = self.rois[self.index]
            self.bounds.setText(f"{tr('recipes.roi_bounds')}  {roi.x}, {roi.y}, {roi.w}, {roi.h}")

    def _overlay(self) -> None:
        self.viewer.set_rois([(roi.name, roi.x, roi.y, roi.w, roi.h) for roi in self.rois])
