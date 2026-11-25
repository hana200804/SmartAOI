"""Recognize label text with the bundled RapidOCR ONNX models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from threading import Lock
from typing import TYPE_CHECKING

import cv2
import numpy as np

from core.models import BBox
from vision.ocr._image import Polygon, crop_image, polygon

if TYPE_CHECKING:
    from rapidocr_onnxruntime import RapidOCR

_engine_lock = Lock()
_engine: RapidOCR | None = None


@dataclass(frozen=True)
class TextLine:
    text: str
    score: float
    polygon: Polygon

    def __post_init__(self) -> None:
        if not isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("OCR returned an invalid text score")


def _recognize(image: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
    # RapidOCR has mutable per-inference state, so serialize use as well as loading.
    global _engine
    with _engine_lock:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR

            _engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_side_len=192)
        rows, _ = _engine(image)
    return rows or []


def read_text(image: np.ndarray, roi: BBox | None = None) -> list[TextLine]:
    """Return text lines with polygons in the original image coordinate space."""
    image = crop_image(image, roi)
    offset = (roi.x, roi.y) if roi else (0, 0)
    scale = 2 if min(image.shape[:2]) < 64 else 1
    working = (
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else image
    )
    rows = _recognize(working)
    if not rows and np.ptp(working):
        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working
        rows = _recognize(cv2.createCLAHE(clipLimit=2.0).apply(gray))
    return [
        TextLine(text, float(score), polygon((np.asarray(points) + 0.5) / scale - 0.5 + offset))
        for points, text, score in rows
    ]


def warmup() -> None:
    """Load the OCR models and run a dummy label through detection and recognition."""
    image = np.full((72, 250, 3), 255, dtype=np.uint8)
    cv2.putText(image, "PCB-000001", (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    read_text(image)
