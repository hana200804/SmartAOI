"""Inspection recipe schema (one recipe per product / board revision).

A recipe is stored as YAML under ``configs/recipes/<name>.yaml``. Every change
bumps ``version`` and is written to the database change log by the
RecipeManager (core/recipe_manager.py).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from core.models import DefectSource


class ROI(BaseModel):
    """Rectangular region of interest in GOLDEN image pixel coordinates."""

    name: str
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    # Golden-sample tolerances (per ROI)
    diff_threshold: int = Field(40, ge=1, le=255, description="abs-diff gray level threshold")
    ssim_threshold: float = Field(0.80, ge=0, le=1, description="ROI SSIM below this => finding")
    min_defect_area_px: int = Field(20, ge=1)
    # Tolerance band for residual misregistration: a pixel is a defect only if the test image is
    # brighter than max_filter(golden, k) or darker than min_filter(golden, k), k = 2*tol+1.
    # 0 = strict pixel-wise comparison.
    edge_tolerance_px: int = Field(2, ge=0, le=10)
    critical: bool = False  # any finding in a critical ROI => FAIL
    enabled: bool = True


class TypeRule(BaseModel):
    """Per defect-type override."""

    min_confidence: float | None = Field(None, ge=0, le=1)
    max_count: int | None = Field(None, ge=0)
    max_area_px: int | None = Field(None, ge=0)
    critical: bool | None = None


class DecisionRules(BaseModel):
    # Defects whose confidence < ignore_below are discarded as noise.
    ignore_below: float = Field(0.25, ge=0, le=1)
    # ignore_below <= conf < fail_confidence  => REVIEW ; conf >= fail_confidence => counts as a real defect
    fail_confidence: float = Field(0.60, ge=0, le=1)
    per_source_fail_confidence: dict[DefectSource, Annotated[float, Field(ge=0, le=1)]] = Field(
        default_factory=dict
    )
    # Image-level anomaly score (normalized 0..1 by the anomaly inspector's threshold calibration)
    anomaly_review_threshold: float = Field(0.40, ge=0, le=1)
    anomaly_fail_threshold: float = Field(0.60, ge=0, le=1)
    critical_defect_types: list[str] = Field(default_factory=lambda: ["short", "open", "missing_component"])
    max_defect_count: int = Field(0, ge=0, description="allowed number of confirmed non-critical defects")
    max_defect_area_px: int | None = Field(None, ge=0, description="a single defect larger than this => FAIL")
    per_type: dict[str, TypeRule] = Field(default_factory=dict)
    require_serial: bool = False  # serial not read => REVIEW
    on_system_error: Literal["FAIL", "REVIEW"] = "REVIEW"  # never PASS
    on_missing_inspector: Literal["FAIL", "REVIEW"] = "REVIEW"

    @model_validator(mode="after")
    def _check_order(self) -> DecisionRules:
        if self.ignore_below > self.fail_confidence:
            raise ValueError("ignore_below must be <= fail_confidence")
        if any(threshold < self.ignore_below for threshold in self.per_source_fail_confidence.values()):
            raise ValueError("per_source_fail_confidence thresholds must be >= ignore_below")
        if self.anomaly_review_threshold > self.anomaly_fail_threshold:
            raise ValueError("anomaly_review_threshold must be <= anomaly_fail_threshold")
        return self


class InspectorConfig(BaseModel):
    """Which inspectors run for this recipe and their parameters."""

    golden: bool = True
    detector: bool = False
    anomaly: bool = False
    ocr: bool = False
    detector_model: str | None = None  # path relative to project root, e.g. models/deeppcb_yolo.onnx
    detector_backend: Literal["onnx", "cuda"] = "onnx"
    detector_conf: float = Field(0.25, ge=0, le=1)
    detector_tile: int | None = None  # tile size for small defects, None = whole image
    anomaly_model: str | None = None  # path to a PatchCore memory bank (.pt/.npz)
    ocr_roi: str | None = None  # ROI name containing serial / QR code


class Recipe(BaseModel):
    name: str  # product code, e.g. "DEEPPCB-DEMO"
    version: str = "1.0.0"
    description: str = ""
    board_type: Literal["bare_pcb", "assembled_pcba"] = "bare_pcb"
    golden_image: str | None = None  # default golden, path relative to project root
    # Optional directory of per-FOV golden images: <golden_library>/<fov_id>.(png|jpg|bmp).
    # Used when InspectionContext.fov_id is set; falls back to golden_image otherwise.
    golden_library: str | None = None
    image_width: int | None = None  # expected acquisition size (None = no check)
    image_height: int | None = None
    alignment: Literal["none", "orb", "akaze", "ecc"] = "orb"
    rois: list[ROI] = Field(default_factory=list)
    inspectors: InspectorConfig = Field(default_factory=InspectorConfig)
    rules: DecisionRules = Field(default_factory=DecisionRules)

    @field_validator("rois")
    @classmethod
    def _unique_roi_names(cls, v: list[ROI]) -> list[ROI]:
        names = [r.name for r in v]
        if len(names) != len(set(names)):
            raise ValueError("ROI names must be unique")
        return v
