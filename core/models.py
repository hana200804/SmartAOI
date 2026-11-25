"""Shared domain models for SmartAOI.

These dataclasses are the *contract* between modules (vision inspectors, decision
engine, database, PLC station, GUI). Keep them free of heavy dependencies
(only numpy + stdlib) so every layer can import them.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class Verdict(str, Enum):
    """Final inspection verdict. There is deliberately no implicit default."""

    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


class DefectSource(str, Enum):
    GOLDEN = "golden"  # golden-sample / classical CV comparison
    DETECTOR = "detector"  # supervised object detector (YOLO)
    ANOMALY = "anomaly"  # unsupervised anomaly model (PatchCore/PaDiM)
    OCR = "ocr"  # identification / marking problems
    SYSTEM = "system"  # camera / model / IO problems


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in *original image pixel* coordinates (x, y = top-left)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass
class Defect:
    """One localized finding produced by any inspector."""

    defect_type: str  # canonical class name, e.g. "open", "short", "missing_component", "anomaly"
    confidence: float  # 0..1 (for anomaly: normalized score of the region)
    bbox: BBox
    source: DefectSource
    roi_name: str | None = None
    area_px: int | None = None  # contour area if known, else bbox area
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_area(self) -> int:
        return self.area_px if self.area_px is not None else self.bbox.area

    def to_dict(self) -> dict[str, Any]:
        return {
            "defect_type": self.defect_type,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox.to_dict(),
            "source": self.source.value,
            "roi_name": self.roi_name,
            "area_px": self.effective_area,
            "extra": self.extra,
        }


@dataclass
class Frame:
    """An acquired image plus acquisition metadata."""

    image: np.ndarray  # BGR uint8, HxWx3 (grayscale inputs are converted by camera layer)
    frame_id: int
    source_id: str
    timestamp: float = field(default_factory=time.time)
    path: str | None = None  # original file path if the source is file based
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InspectionContext:
    """Production context of the unit under test."""

    product_code: str
    serial_number: str | None = None
    line_name: str = "LINE-SIM-01"
    station_name: str = "AOI-01"
    shift_code: str = "A"
    operator: str = "operator"
    part_id: int | None = None  # PLC sequence id (used for de-duplication)
    # Field-of-view id. Real AOI machines image a board as several FOVs and keep one golden
    # image per FOV; the golden inspector looks the golden up by this id (see Recipe.golden_library).
    fov_id: str | None = None
    simulated: bool = True  # True unless the frame came from real hardware


@dataclass
class InspectorOutput:
    """Raw output of one inspector (before the decision engine)."""

    inspector: str  # e.g. "golden", "yolo", "patchcore", "ocr"
    ok: bool  # False => inspector failed to run (system error); never treat as PASS
    defects: list[Defect] = field(default_factory=list)
    anomaly_score: float | None = None  # image-level score (anomaly inspectors)
    anomaly_map: np.ndarray | None = None  # float32 HxW in original image size, 0..1 normalized
    elapsed_ms: float = 0.0
    model_version: str | None = None
    error: str | None = None
    error_code: int = 0  # see core.errors.ErrorCode
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. {"serial": "...", "codes": [...]}


@dataclass
class Decision:
    verdict: Verdict
    reasons: list[str]
    error_code: int = 0


@dataclass
class InspectionResult:
    """Everything persisted / displayed about one inspection."""

    inspection_id: str
    context: InspectionContext
    recipe_name: str
    recipe_version: str
    verdict: Verdict
    reasons: list[str]
    defects: list[Defect]
    outputs: list[InspectorOutput]
    started_at: float
    total_ms: float
    error_code: int = 0
    image_path: str | None = None
    result_image_path: str | None = None
    anomaly_score: float | None = None

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def max_confidence(self) -> float | None:
        return max((d.confidence for d in self.defects), default=None)
