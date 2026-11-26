"""Compare the Golden-only and Golden + YOLO recipes on the official DeepPCB test split."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2

from app.services.inspector_factory import build_inspectors
from core.decision_engine import DecisionEngine
from core.inspection_pipeline import InspectionPipeline
from core.models import DefectSource, Frame, InspectionContext, Verdict
from core.recipe import Recipe
from core.recipe_manager import RecipeManager
from industrial.camera.sim_source import items_from_deeppcb
from vision.preprocessing.image_io import load_image

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("datasets/raw/deeppcb/PCBData")
OUTPUT = Path("evaluation/reports/decision_line_deeppcb.json")
COHORTS = ("defective", "good_templates")
SEED = 1234
LOGGER = logging.getLogger(__name__)


def _pipeline(recipe: Recipe) -> InspectionPipeline:
    inspectors, statuses = build_inspectors(recipe, ROOT)
    unavailable = [f"{status.name}: {status.detail}" for status in statuses if not status.available]
    if unavailable:
        raise RuntimeError(f"Cannot evaluate {recipe.name}: {', '.join(unavailable)}")
    return InspectionPipeline(recipe, inspectors, DecisionEngine())


def _summary(counts: dict[str, Counter[Verdict]], errors: dict[str, Counter[int]]) -> dict[str, Any]:
    defective, good = (counts[cohort] for cohort in COHORTS)
    return {
        "counts": {
            cohort: {verdict.value: counts[cohort][verdict] for verdict in Verdict} for cohort in COHORTS
        },
        "escape_rate": defective[Verdict.PASS] / defective.total(),
        "false_reject_rate": good[Verdict.FAIL] / good.total(),
        "review_rate": (defective[Verdict.REVIEW] + good[Verdict.REVIEW])
        / (defective.total() + good.total()),
        "review_rate_by_cohort": {
            cohort: counts[cohort][Verdict.REVIEW] / counts[cohort].total() for cohort in COHORTS
        },
        "system_error_counts": {cohort: errors[cohort].total() for cohort in COHORTS},
        "system_error_counts_by_code": {cohort: dict(sorted(errors[cohort].items())) for cohort in COHORTS},
    }


def evaluate(dataset: Path, baseline: Recipe, combined: Recipe, library: Path) -> dict[str, Any]:
    """Replay each defective image and its unmodified reference through both pipelines."""
    items = items_from_deeppcb(dataset, split="test")
    if not items:
        raise ValueError(f"No test pairs in {dataset / 'test.txt'}")
    if not baseline.inspectors.golden or baseline.inspectors.detector:
        raise ValueError(f"{baseline.name} must enable Golden and disable YOLO")
    if not (combined.inspectors.golden and combined.inspectors.detector):
        raise ValueError(f"{combined.name} must enable Golden and YOLO")
    floor = combined.inspectors.detector_conf
    threshold = combined.rules.per_source_fail_confidence[DefectSource.DETECTOR]

    # Use the demo's <fov_id>.jpg naming convention with the exact official references.
    for item in items:
        if not item.ground_truth["boxes"] or item.golden_path is None:
            raise ValueError(f"Expected a labeled defect image and reference for FOV {item.fov_id}")
        (library / f"{item.fov_id}.jpg").symlink_to(Path(item.golden_path).resolve())

    recipes = {"golden_only": baseline, "golden_and_detector": combined}
    pipelines = {
        mode: _pipeline(recipe.model_copy(update={"golden_library": str(library)}))
        for mode, recipe in recipes.items()
    }
    counts: dict[str, dict[str, Counter[Verdict]]] = {
        mode: {cohort: Counter() for cohort in COHORTS} for mode in pipelines
    }
    errors: dict[str, dict[str, Counter[int]]] = {
        mode: {cohort: Counter() for cohort in COHORTS} for mode in pipelines
    }
    transitions: dict[str, Counter[str]] = {cohort: Counter() for cohort in COHORTS}
    band_reviews: Counter[str] = Counter()
    versions = {
        inspector.name: inspector.version for inspector in pipelines["golden_and_detector"].inspectors
    }
    LOGGER.info("Replaying %d official DeepPCB test pairs (simulated=True)", len(items))
    for pair_number, item in enumerate(items):
        for offset, (cohort, path) in enumerate(
            zip(COHORTS, (item.image_path, item.golden_path), strict=True)
        ):
            assert path is not None
            frame = Frame(
                load_image(path),
                frame_id=pair_number * len(COHORTS) + offset,
                source_id="deeppcb-offline-replay",
                path=str(path),
                metadata={"simulated": True},
            )
            results = {}
            for mode, pipeline in pipelines.items():
                cv2.setRNGSeed(SEED)
                context = InspectionContext(product_code=baseline.name, fov_id=item.fov_id, simulated=True)
                result = results[mode] = pipeline.run(frame, context)
                counts[mode][cohort][result.verdict] += 1
                if result.error_code or any(not output.ok for output in result.outputs):
                    errors[mode][cohort][result.error_code] += 1

            before, after = (results[mode] for mode in pipelines)
            transitions[cohort][f"{before.verdict.value}->{after.verdict.value}"] += 1
            if (
                before.verdict is Verdict.PASS
                and after.verdict is Verdict.REVIEW
                and not after.error_code
                and all(output.ok for output in after.outputs)
                and any(
                    defect.source is DefectSource.DETECTOR and floor <= defect.confidence < threshold
                    for defect in after.defects
                )
            ):
                band_reviews[cohort] += 1
        if (pair_number + 1) % 100 == 0:
            LOGGER.info("Replayed %d/%d test pairs (simulated=True)", pair_number + 1, len(items))

    return {
        "recipes": {
            mode: {
                "name": recipe.name,
                "version": recipe.version,
                "rules": recipe.rules.model_dump(mode="json"),
            }
            for mode, recipe in recipes.items()
        },
        "golden_version": versions["golden"],
        "detector": {
            "artifact": combined.inspectors.detector_model,
            "version": versions["detector"],
            "review_floor": floor,
            "fail_confidence": threshold,
        },
        "pairs": len(items),
        "configurations": {mode: _summary(counts[mode], errors[mode]) for mode in pipelines},
        "paired_transitions": {cohort: dict(sorted(transitions[cohort].items())) for cohort in COHORTS},
        "pass_to_review_from_detector_band": {
            cohort: {"count": band_reviews[cohort], "rate": band_reviews[cohort] / len(items)}
            for cohort in COHORTS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    manager = RecipeManager(ROOT / "configs/recipes")
    baseline = manager.load("deeppcb_demo")
    combined = manager.load("deeppcb_golden_yolo")
    with TemporaryDirectory(prefix="smartaoi-deeppcb-") as directory:
        results = evaluate(args.dataset, baseline, combined, Path(directory))
    report = {
        "command": [sys.executable, "-m", "evaluation.decision_line_deeppcb", *sys.argv[1:]],
        "dataset": str(args.dataset),
        "split": "official test",
        "simulated": True,
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "opencv_rng_seed": SEED,
            "onnxruntime": version("onnxruntime"),
        },
        **results,
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
