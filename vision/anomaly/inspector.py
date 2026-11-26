"""Fail-safe SmartAOI adapter for calibrated anomaly models."""

from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Self

import cv2
import numpy as np

from core.errors import ErrorCode, InferenceError, SmartAOIError
from core.interfaces import Inspector
from core.models import BBox, Defect, DefectSource, InspectionContext, InspectorOutput
from vision.anomaly.artifact import AnomalyModel, read_artifact
from vision.anomaly.backbone import validate_image
from vision.anomaly.calibration import NormalScoreCalibration, normalize
from vision.anomaly.fusion import GoldenFusion

logger = logging.getLogger(__name__)


class AnomalyInspector(Inspector):
    name = "anomaly"

    def __init__(
        self,
        model: AnomalyModel,
        threshold: float,
        version: str,
        *,
        pixel_threshold: float = 0.5,
        min_area: int = 20,
        calibration: NormalScoreCalibration | None = None,
        fusion: GoldenFusion | None = None,
    ) -> None:
        if not isfinite(threshold) or threshold <= 0 or not 0 <= pixel_threshold <= 1 or min_area < 1:
            raise ValueError("Invalid anomaly inspector threshold or minimum area")
        if calibration is not None and calibration.review_raw != threshold:
            raise ValueError("Anomaly threshold must match the normal calibration anchor")
        if fusion is not None and calibration is None:
            raise ValueError("Golden fusion requires calibrated PatchCore scores")
        self.model = model
        self.threshold = threshold
        self._version = version
        self.pixel_threshold = pixel_threshold
        self.min_area = min_area
        self.calibration = calibration
        self.fusion = fusion

    @classmethod
    def from_artifact(
        cls, path: str | Path, device: str = "auto", *, pixel_threshold: float = 0.5, min_area: int = 20
    ) -> Self:
        artifact = read_artifact(path, device)
        return cls(
            artifact.model,
            artifact.threshold,
            artifact.version,
            pixel_threshold=pixel_threshold,
            min_area=min_area,
            calibration=artifact.calibration,
            fusion=artifact.fusion,
        )

    @property
    def version(self) -> str:
        return self._version

    def warmup(self) -> None:
        size = self.model.image_size
        score, _ = self.model.predict(np.zeros((size, size, 3), np.uint8))
        if not isfinite(score):
            raise InferenceError("Anomaly warmup returned a nonfinite score")

    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        start = perf_counter()
        try:
            validate_image(image)
            raw_score, raw_map = self.model.predict(image)
            if (
                not isfinite(raw_score)
                or raw_score < 0
                or raw_map.shape != image.shape[:2]
                or raw_map.dtype != np.float32
                or not np.isfinite(raw_map).all()
            ):
                raise InferenceError("Invalid anomaly score or map")
            if self.calibration is None:
                score = normalize(raw_score, self.threshold)
                anomaly_map = normalize(raw_map, self.threshold)
            else:
                score = self.calibration.normalize(raw_score)
                anomaly_map = self.calibration.normalize(raw_map)
            if self.fusion is not None:
                fused = self.fusion.raw_score(image, score)
                return InspectorOutput(
                    inspector=self.name,
                    ok=True,
                    anomaly_score=self.fusion.calibration.normalize(fused),
                    anomaly_map=anomaly_map,
                    elapsed_ms=(perf_counter() - start) * 1000,
                    model_version=self.version,
                    extra={
                        "raw_score": fused,
                        "patchcore_raw_score": raw_score,
                        "threshold": self.fusion.calibration.review_raw,
                        "anomaly_map_source": "patchcore",
                    },
                )
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                (anomaly_map > self.pixel_threshold).astype(np.uint8), connectivity=8
            )
            defects = []
            for component in range(1, count):
                x, y, w, h, area = map(int, stats[component])
                if area >= self.min_area:
                    region = np.s_[y : y + h, x : x + w]
                    confidence = float(anomaly_map[region][labels[region] == component].max())
                    defects.append(
                        Defect("anomaly", confidence, BBox(x, y, w, h), DefectSource.ANOMALY, area_px=area)
                    )
            return InspectorOutput(
                inspector=self.name,
                ok=True,
                defects=defects,
                anomaly_score=score,
                anomaly_map=anomaly_map,
                elapsed_ms=(perf_counter() - start) * 1000,
                model_version=self.version,
                extra={"raw_score": raw_score, "threshold": self.threshold},
            )
        except Exception as error:
            code = error.code if isinstance(error, SmartAOIError) else ErrorCode.MODEL_INFERENCE_FAILED
            logger.warning("Anomaly inspection failed: %s", error)
            return InspectorOutput(
                inspector=self.name,
                ok=False,
                error=str(error),
                error_code=code,
                elapsed_ms=(perf_counter() - start) * 1000,
                model_version=self.version,
            )
