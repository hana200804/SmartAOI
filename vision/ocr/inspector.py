"""Inspection pipeline adapter for label identification."""

import logging
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Self

import numpy as np

from core.errors import ErrorCode, RecipeError, SmartAOIError
from core.interfaces import Inspector
from core.models import BBox, InspectionContext, InspectorOutput
from core.recipe import Recipe
from vision.ocr import text_ocr
from vision.ocr._image import crop_image
from vision.ocr.codes import read_codes
from vision.ocr.serial import SerialPolicy, extract_serial

log = logging.getLogger(__name__)


class OcrInspector(Inspector):
    name = "ocr"

    def __init__(self, roi: BBox | None = None, policy: SerialPolicy | None = None) -> None:
        self.roi = roi
        self.policy = policy if policy is not None else SerialPolicy()

    @classmethod
    def from_recipe(cls, recipe: Recipe, root: Path, policy: SerialPolicy | None = None) -> Self:
        """Resolve the recipe label ROI. Model files are bundled with RapidOCR."""
        name = recipe.inspectors.ocr_roi
        if name is None:
            return cls(policy=policy)
        for roi in recipe.rois:
            if roi.name == name and roi.enabled:
                return cls(BBox(roi.x, roi.y, roi.w, roi.h), policy)
        raise RecipeError(f"OCR ROI is missing or disabled: {name}")

    def warmup(self) -> None:
        text_ocr.warmup()

    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        started = perf_counter()
        out = InspectorOutput(inspector=self.name, ok=True)
        try:
            cropped = crop_image(image, self.roi)
            codes = read_codes(cropped)
            text = text_ocr.read_text(image, self.roi)
            serial = extract_serial(codes, text, self.policy)
            code_details = [asdict(code) for code in codes]
            if self.roi is not None:
                for item in code_details:
                    item["polygon"] = tuple((x + self.roi.x, y + self.roi.y) for x, y in item["polygon"])
            out.extra = {
                "serial": serial.serial,
                "serial_source": serial.source,
                "codes": code_details,
                "text": [asdict(line) for line in text],
                "reason": serial.reason,
            }
        except Exception as exc:
            log.exception("Label inspection failed")
            out.ok = False
            out.error = str(exc)
            if isinstance(exc, SmartAOIError):
                out.error_code = int(exc.code)
            elif isinstance(exc, (FileNotFoundError, ImportError)):
                out.error_code = int(ErrorCode.MODEL_NOT_FOUND)
            else:
                out.error_code = int(ErrorCode.MODEL_INFERENCE_FAILED)
        out.elapsed_ms = (perf_counter() - started) * 1000
        return out
