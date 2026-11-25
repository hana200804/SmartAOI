"""Build the Inspector list for a recipe.

Heavy modules (torch, onnxruntime, rapidocr) are imported lazily so the app starts
without them. If an enabled inspector cannot be built (missing model file, missing
dependency, bad config) it is replaced by an ``UnavailableInspector`` that reports
``ok=False`` on every call: the line keeps running, every unit goes to the recipe's
``on_system_error`` verdict (never PASS), and the GUI shows which model is down.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.errors import ErrorCode, SmartAOIError
from core.interfaces import Inspector
from core.models import InspectionContext, InspectorOutput
from core.recipe import Recipe

log = logging.getLogger(__name__)


class UnavailableInspector(Inspector):
    def __init__(self, name: str, reason: str, code: int):
        self.name = name
        self.reason = reason
        self.code = int(code)

    @property
    def version(self) -> str:
        return "unavailable"

    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        return InspectorOutput(self.name, ok=False, error=self.reason, error_code=self.code)


@dataclass
class InspectorStatus:
    name: str
    available: bool
    version: str
    detail: str = ""


def _resolve(root: Path, rel: str | None) -> Path | None:
    if rel is None:
        return None
    p = Path(rel)
    return p if p.is_absolute() else root / p


def _build_one(name: str, recipe: Recipe, root: Path) -> Inspector:
    cfg = recipe.inspectors
    if name == "golden":
        from vision.golden.inspector import GoldenSampleInspector

        return GoldenSampleInspector.from_recipe(recipe, root)
    if name == "anomaly":
        from core.errors import ModelNotFoundError
        from vision.anomaly.inspector import AnomalyInspector

        path = _resolve(root, cfg.anomaly_model)
        if path is None or not path.is_file():
            raise ModelNotFoundError(f"anomaly model not found: {cfg.anomaly_model}")
        return AnomalyInspector.from_artifact(path)
    if name == "detector":
        from vision.detection.inspector import DetectorInspector

        return DetectorInspector.from_recipe(recipe, root)
    if name == "ocr":
        from vision.ocr.inspector import OcrInspector

        return OcrInspector.from_recipe(recipe, root)
    raise ValueError(f"unknown inspector {name}")


def build_inspectors(recipe: Recipe, root: Path) -> tuple[list[Inspector], list[InspectorStatus]]:
    """Return inspectors in execution order (ocr first so the serial is known early)."""
    cfg = recipe.inspectors
    order = [("ocr", cfg.ocr), ("golden", cfg.golden), ("detector", cfg.detector), ("anomaly", cfg.anomaly)]
    inspectors: list[Inspector] = []
    status: list[InspectorStatus] = []
    for name, enabled in order:
        if not enabled:
            continue
        try:
            insp = _build_one(name, recipe, root)
            status.append(InspectorStatus(name, True, insp.version))
        except SmartAOIError as e:
            log.error("inspector %s unavailable: %s", name, e)
            insp = UnavailableInspector(name, str(e), e.code)
            status.append(InspectorStatus(name, False, "unavailable", str(e)))
        except Exception as e:  # ImportError, ValueError, ...
            log.exception("inspector %s could not be built", name)
            code = (
                ErrorCode.MODEL_NOT_FOUND
                if isinstance(e, (ImportError, FileNotFoundError))
                else ErrorCode.INTERNAL
            )
            insp = UnavailableInspector(name, f"{type(e).__name__}: {e}", code)
            status.append(InspectorStatus(name, False, "unavailable", f"{type(e).__name__}: {e}"))
        inspectors.append(insp)
    return inspectors, status
