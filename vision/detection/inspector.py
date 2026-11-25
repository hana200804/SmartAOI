"""Fail-safe SmartAOI adapter for ONNX Runtime YOLO detection."""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import numpy as np

from core.errors import ErrorCode, ModelNotFoundError, RecipeError, SmartAOIError
from core.interfaces import Inspector
from core.models import Defect, DefectSource, InspectionContext, InspectorOutput
from core.recipe import Recipe
from vision.detection.classes import make_composite
from vision.detection.tiling import predict_tiled
from vision.detection.yolo_onnx import YoloOnnxDetector
from vision.golden.library import GoldenLibrary
from vision.preprocessing.image_io import validate_image

LOGGER = logging.getLogger(__name__)


class DetectorInspector(Inspector):
    name = "detector"

    def __init__(
        self, detector: YoloOnnxDetector, tile: int | None = None, golden: GoldenLibrary | None = None
    ) -> None:
        if tile is not None and tile <= 0:
            raise RecipeError("detector_tile must be positive")
        if detector.input_mode == "composite" and golden is None:
            raise RecipeError("A composite detector requires a golden library or image")
        self.detector, self.tile, self.golden = detector, tile, golden
        with detector.model_path.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        self._version = f"{detector.model_path.name}+{digest[:12]}"

    @classmethod
    def from_recipe(cls, recipe: Recipe, root: str | Path) -> DetectorInspector:
        root = Path(root)
        settings = recipe.inspectors
        if not settings.detector_model:
            raise ModelNotFoundError("Recipe does not specify a detector model")
        detector = YoloOnnxDetector(root / settings.detector_model, imgsz=None, conf=settings.detector_conf)
        golden = None
        if detector.input_mode == "composite" and (recipe.golden_image or recipe.golden_library):
            golden = GoldenLibrary(
                root / recipe.golden_image if recipe.golden_image else None,
                root / recipe.golden_library if recipe.golden_library else None,
            )
        return cls(detector, settings.detector_tile, golden)

    @property
    def version(self) -> str:
        return self._version

    def warmup(self) -> None:
        size = self.detector.imgsz
        self.detector.predict(np.zeros((size, size, 3), dtype=np.uint8))

    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        start = time.perf_counter()
        result = InspectorOutput(inspector=self.name, ok=False, model_version=self.version)
        try:
            validate_image(image)
            if self.detector.input_mode == "composite" and self.golden is not None:
                image = make_composite(image, self.golden.get(context.fov_id))
            predictions = (
                predict_tiled(self.detector, image, self.tile)
                if self.tile is not None
                else self.detector.predict(image)
            )
            result.defects = [
                Defect(d.class_name, d.confidence, d.bbox, DefectSource.DETECTOR) for d in predictions
            ]
            result.ok = True
        except Exception as exc:
            result.error = str(exc)
            result.error_code = int(
                exc.code if isinstance(exc, SmartAOIError) else ErrorCode.MODEL_INFERENCE_FAILED
            )
            LOGGER.warning("Detector inference failed (simulated=%s): %s", context.simulated, exc)
        result.elapsed_ms = (time.perf_counter() - start) * 1000
        return result
