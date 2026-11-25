"""Shared inspection image viewer: zoom (wheel), pan (drag), overlay toggles, ROI drawing."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from app.services.annotate import heatmap_overlay
from core.models import Defect, DefectSource

SOURCE_COLOR = {
    DefectSource.GOLDEN: "#ffa000",
    DefectSource.DETECTOR: "#e63228",
    DefectSource.ANOMALY: "#c800c8",
    DefectSource.OCR: "#00c8c8",
    DefectSource.SYSTEM: "#ff0000",
}


def ndarray_to_qimage(img: np.ndarray) -> QImage:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class ImageViewer(QGraphicsView):
    """``set_image(bgr)``, ``set_defects(list[Defect])``, ``set_heatmap(map 0..1 | None)``,
    ``show_boxes(bool)``, ``show_heatmap(bool)``, ``fit()``; ROI mode via ``set_roi_mode(True)``
    emits ``roi_drawn(x, y, w, h)`` in image pixel coordinates. ``set_rois([(name,x,y,w,h)])``
    draws existing ROIs."""

    roi_drawn = Signal(int, int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#111316")))
        self._pix = QGraphicsPixmapItem()
        self.scene().addItem(self._pix)
        self._image: np.ndarray | None = None
        self._heat: np.ndarray | None = None
        self._defects: list[Defect] = []
        self._box_items: list = []
        self._roi_items: list = []
        self._show_boxes = True
        self._show_heat = False
        self._roi_mode = False
        self._drag_start = None
        self._rubber: QGraphicsRectItem | None = None

    # ------------------------------------------------------------------ content
    def set_image(self, img: np.ndarray | None, *, keep_view: bool = False) -> None:
        self._image = img
        self._render()
        if not keep_view:
            self.fit()

    def set_heatmap(self, m: np.ndarray | None) -> None:
        self._heat = m
        self._render()

    def set_defects(self, defects: list[Defect]) -> None:
        self._defects = [d for d in defects if d.bbox.area > 0]
        self._draw_boxes()

    def set_rois(self, rois: list[tuple[str, int, int, int, int]]) -> None:
        for it in self._roi_items:
            self.scene().removeItem(it)
        self._roi_items = []
        pen = QPen(QColor("#3d86d6"), 0, Qt.PenStyle.DashLine)
        for name, x, y, w, h in rois:
            r = self.scene().addRect(QRectF(x, y, w, h), pen)
            t = QGraphicsSimpleTextItem(name)
            t.setBrush(QColor("#3d86d6"))
            t.setPos(x + 2, y + 2)
            self.scene().addItem(t)
            self._roi_items += [r, t]

    def show_boxes(self, on: bool) -> None:
        self._show_boxes = on
        self._draw_boxes()

    def show_heatmap(self, on: bool) -> None:
        self._show_heat = on
        self._render()

    def fit(self) -> None:
        if not self._pix.pixmap().isNull():
            self.fitInView(self._pix, Qt.AspectRatioMode.KeepAspectRatio)

    def _render(self) -> None:
        if self._image is None:
            self._pix.setPixmap(QPixmap())
            return
        img = self._image
        if self._show_heat and self._heat is not None:
            img = heatmap_overlay(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), self._heat)
        self._pix.setPixmap(QPixmap.fromImage(ndarray_to_qimage(img)))
        self.scene().setSceneRect(QRectF(self._pix.pixmap().rect()))
        self._draw_boxes()

    def _draw_boxes(self) -> None:
        for it in self._box_items:
            self.scene().removeItem(it)
        self._box_items = []
        if not self._show_boxes:
            return
        for d in self._defects:
            color = QColor(SOURCE_COLOR.get(d.source, "#ffff00"))
            pen = QPen(color, 0)
            pen.setWidthF(2.0)
            pen.setCosmetic(True)
            r = self.scene().addRect(QRectF(d.bbox.x, d.bbox.y, d.bbox.w, d.bbox.h), pen)
            t = QGraphicsSimpleTextItem(f"{d.defect_type} {d.confidence:.2f}")
            t.setBrush(color)
            t.setFlag(QGraphicsSimpleTextItem.GraphicsItemFlag.ItemIgnoresTransformations)
            t.setPos(d.bbox.x, max(0, d.bbox.y - 14))
            self.scene().addItem(t)
            self._box_items += [r, t]

    # ------------------------------------------------------------------ interaction
    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.fit()

    def set_roi_mode(self, on: bool) -> None:
        self._roi_mode = on
        self.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag)
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = self.mapToScene(event.position().toPoint())
            self._rubber = self.scene().addRect(
                QRectF(self._drag_start, self._drag_start), QPen(QColor("#00e676"), 0)
            )
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and self._rubber is not None and self._drag_start is not None:
            self._rubber.setRect(
                QRectF(self._drag_start, self.mapToScene(event.position().toPoint())).normalized()
            )
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._roi_mode and self._rubber is not None:
            r = self._rubber.rect().intersected(self.scene().sceneRect())
            self.scene().removeItem(self._rubber)
            self._rubber, self._drag_start = None, None
            if r.width() >= 4 and r.height() >= 4:
                self.roi_drawn.emit(int(r.x()), int(r.y()), int(r.width()), int(r.height()))
            return
        super().mouseReleaseEvent(event)
