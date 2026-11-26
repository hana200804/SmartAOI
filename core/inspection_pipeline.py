"""Inspection pipeline: one frame in, one persisted InspectionResult out.

Responsibilities (and nothing more):
1. Basic image sanity check (inspectors do their own detailed validation).
2. Run the recipe's inspectors sequentially, timing each one, and convert any
   exception into an ``InspectorOutput(ok=False)`` so a crash can never become PASS.
3. Ask the DecisionEngine for PASS / FAIL / REVIEW.
4. Persist images + result. A persistence failure downgrades PASS to REVIEW
   (the unit cannot be traced, so it must not ship silently).

Inspectors, decision engine, repository and image store are injected, which keeps
this module free of torch / GUI / database driver imports and easy to unit-test.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

import numpy as np

from core.errors import ErrorCode, SmartAOIError
from core.interfaces import Inspector
from core.models import (
    BBox,
    Decision,
    Defect,
    DefectSource,
    Frame,
    InspectionContext,
    InspectionResult,
    InspectorOutput,
    Verdict,
)
from core.recipe import Recipe

log = logging.getLogger(__name__)


class DecisionEngineLike(Protocol):
    def decide(
        self,
        outputs: list[InspectorOutput],
        rules: Any,
        *,
        required: set[str] = ...,
        critical_rois: set[str] = ...,
        serial_number: str | None = ...,
    ) -> Decision: ...


class RepositoryLike(Protocol):
    def save_result(self, result: InspectionResult) -> int: ...


class ImageStoreLike(Protocol):
    def save(self, inspection_id: str, raw: np.ndarray | None, annotated: np.ndarray | None, when: Any): ...


AnnotateFn = Callable[[np.ndarray, InspectionResult], np.ndarray]


@dataclass
class PipelineStats:
    processed: int = 0
    by_verdict: dict[str, int] = field(default_factory=lambda: {v.value: 0 for v in Verdict})
    system_errors: int = 0
    persist_errors: int = 0
    last_total_ms: float = 0.0


def required_inspectors(recipe: Recipe) -> set[str]:
    """Inspector names the recipe enables; each must report or the unit is not PASS."""
    cfg = recipe.inspectors
    names = {"golden": cfg.golden, "detector": cfg.detector, "anomaly": cfg.anomaly, "ocr": cfg.ocr}
    return {n for n, on in names.items() if on}


def _system_output(name: str, message: str, code: int) -> InspectorOutput:
    return InspectorOutput(
        inspector=name,
        ok=False,
        error=message,
        error_code=int(code),
        defects=[
            Defect("system_error", 1.0, BBox(0, 0, 0, 0), DefectSource.SYSTEM, extra={"message": message})
        ],
    )


class InspectionPipeline:
    def __init__(
        self,
        recipe: Recipe,
        inspectors: Sequence[Inspector],
        decision_engine: DecisionEngineLike,
        *,
        repository: RepositoryLike | None = None,
        image_store: ImageStoreLike | None = None,
        annotate: AnnotateFn | None = None,
        save_raw: str = "all",  # "all" | "fail_review" | "none"
        config_hash: str | None = None,
    ) -> None:
        self.recipe = recipe
        self.inspectors = list(inspectors)
        self.engine = decision_engine
        self.repository = repository
        self.image_store = image_store
        self.annotate = annotate
        self.save_raw = save_raw
        self.config_hash = config_hash
        self.stats = PipelineStats()
        self._required = required_inspectors(recipe)
        self._critical_rois = {r.name for r in recipe.rois if r.critical and r.enabled}

    # ------------------------------------------------------------------ public API
    def warmup(self) -> None:
        for insp in self.inspectors:
            try:
                insp.warmup()
            except Exception:  # warmup failure is reported on first inspect, not fatal here
                log.exception("warmup failed for inspector %s", insp.name)

    def run(self, frame: Frame, context: InspectionContext) -> InspectionResult:
        """Inspect one frame. Never raises for data/model/IO problems."""
        started = time.time()
        t0 = time.perf_counter()
        outputs = self._run_inspectors(frame.image, context)
        return self._finish(frame.image, context, outputs, started, t0)

    def run_acquisition_error(self, context: InspectionContext, exc: BaseException) -> InspectionResult:
        """Record a unit whose image could not be acquired (camera timeout/disconnect)."""
        started = time.time()
        t0 = time.perf_counter()
        code = exc.code if isinstance(exc, SmartAOIError) else ErrorCode.CAMERA_DISCONNECTED
        outputs = [_system_output("camera", f"acquisition failed: {exc}", code)]
        return self._finish(None, context, outputs, started, t0)

    # ------------------------------------------------------------------ internals
    def _run_inspectors(self, image: np.ndarray | None, context: InspectionContext) -> list[InspectorOutput]:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return [_system_output("pipeline", "empty or missing image", ErrorCode.IMAGE_INVALID)]
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            return [
                _system_output(
                    "pipeline", f"unsupported image {image.dtype} ndim={image.ndim}", ErrorCode.IMAGE_INVALID
                )
            ]
        h, w = image.shape[:2]
        r = self.recipe
        if r.image_width and r.image_height and (w, h) != (r.image_width, r.image_height):
            return [
                _system_output(
                    "pipeline",
                    f"image size {w}x{h} != recipe {r.image_width}x{r.image_height}",
                    ErrorCode.IMAGE_SIZE_MISMATCH,
                )
            ]

        outputs: list[InspectorOutput] = []
        for insp in self.inspectors:
            t = time.perf_counter()
            try:
                out = insp.inspect(image, context)
            except SmartAOIError as e:
                log.warning("inspector %s raised %s", insp.name, e)
                out = _system_output(insp.name, str(e), e.code)
            except Exception as e:  # contract violation: inspectors should not raise
                log.exception("inspector %s crashed", insp.name)
                out = _system_output(insp.name, f"{type(e).__name__}: {e}", ErrorCode.INTERNAL)
            if not out.elapsed_ms:
                out.elapsed_ms = (time.perf_counter() - t) * 1000.0
            if out.model_version is None:
                try:
                    out.model_version = insp.version
                except Exception:
                    out.model_version = "unknown"
            outputs.append(out)
        return outputs

    def _finish(
        self,
        image: np.ndarray | None,
        context: InspectionContext,
        outputs: list[InspectorOutput],
        started: float,
        t0: float,
    ) -> InspectionResult:
        serial = context.serial_number or self._serial_from_outputs(outputs)
        if serial and not context.serial_number:
            context.serial_number = serial
        try:
            decision = self.engine.decide(
                outputs,
                self.recipe.rules,
                required=self._required,
                critical_rois=self._critical_rois,
                serial_number=serial,
            )
        except Exception as e:  # a broken rule set must not ship units
            log.exception("decision engine failed")
            decision = Decision(
                Verdict(self.recipe.rules.on_system_error), [f"DECISION_ERROR: {e}"], ErrorCode.INTERNAL
            )

        defects = [d for o in outputs for d in o.defects]
        scores = [o.anomaly_score for o in outputs if o.anomaly_score is not None]
        result = InspectionResult(
            inspection_id=InspectionResult.new_id(),
            context=context,
            recipe_name=self.recipe.name,
            recipe_version=self.recipe.version,
            verdict=decision.verdict,
            reasons=list(decision.reasons),
            defects=defects,
            outputs=outputs,
            started_at=started,
            # inspection time = acquisition hand-off -> decision (persistence excluded, logged separately)
            total_ms=(time.perf_counter() - t0) * 1000.0,
            error_code=int(decision.error_code),
            anomaly_score=max(scores) if scores else None,
        )
        self._persist(image, result)
        self._update_stats(result)
        return result

    @staticmethod
    def _serial_from_outputs(outputs: list[InspectorOutput]) -> str | None:
        for o in outputs:
            s = o.extra.get("serial") if o.ok else None
            if s:
                return str(s)
        return None

    def _persist(self, image: np.ndarray | None, result: InspectionResult) -> None:
        try:
            if self.image_store is not None and image is not None:
                keep_raw = self.save_raw == "all" or (
                    self.save_raw == "fail_review" and result.verdict is not Verdict.PASS
                )
                annotated = self.annotate(image, result) if self.annotate else None

                raw_path, res_path = self.image_store.save(
                    result.inspection_id,
                    image if keep_raw else None,
                    annotated,
                    datetime.fromtimestamp(result.started_at),
                )
                result.image_path, result.result_image_path = raw_path, res_path
            if self.repository is not None:
                self.repository.save_result(result)
        except Exception as e:
            self.stats.persist_errors += 1
            log.error("persisting inspection %s failed: %s", result.inspection_id, e)
            result.reasons.append(f"DB_WRITE_FAILED: {e}")
            if result.verdict is Verdict.PASS:
                result.verdict = Verdict.REVIEW
            if not result.error_code:
                result.error_code = int(ErrorCode.DATABASE_WRITE_FAILED)

    def _update_stats(self, result: InspectionResult) -> None:
        s = self.stats
        s.processed += 1
        s.by_verdict[result.verdict.value] += 1
        if any(not o.ok for o in result.outputs):
            s.system_errors += 1
        s.last_total_ms = result.total_ms
