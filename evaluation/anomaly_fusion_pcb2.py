"""Build the CPU PCB2 fusion artifact and verify recipe verdicts on held-out VisA."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import cv2
import torch

from app.services.inspector_factory import build_inspectors
from core.decision_engine import DecisionEngine
from core.models import InspectionContext, Verdict
from core.recipe_manager import RecipeManager
from evaluation.anomaly_escape_study import REPORT as STUDY_REPORT
from evaluation.anomaly_escape_study import make_split, partition_info
from evaluation.anomaly_eval_visa import Sample, read_image
from evaluation.anomaly_line_operating_point import new_confusion, summarize
from evaluation.golden_eval_visa import Sample as GoldenSample
from evaluation.golden_eval_visa import fit_golden
from scripts.download_visa import DEFAULT_ROOT, SPLIT_CSV
from vision.anomaly.artifact import save_artifact
from vision.anomaly.backbone import FeatureBackbone
from vision.anomaly.calibration import NormalScoreCalibration
from vision.anomaly.fusion import GoldenBlobScore, GoldenFusion
from vision.anomaly.inspector import AnomalyInspector
from vision.anomaly.patchcore import PatchCore

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("evaluation/reports/anomaly_fusion_pcb2.json")


def load_calibration(values: dict[str, Any]) -> NormalScoreCalibration:
    calibration = NormalScoreCalibration(**{key: value for key, value in values.items() if key != "fail_raw"})
    if "fail_raw" in values and calibration.fail_raw != values["fail_raw"]:
        raise ValueError("Study FAIL threshold disagrees with the stored calibration")
    return calibration


def require_study_sources(root: Path, study: dict[str, Any]) -> None:
    if hashlib.sha256((root / SPLIT_CSV).read_bytes()).hexdigest() != study["split_csv_sha256"]:
        raise ValueError("VisA split CSV differs from the CPU study")
    for name, expected in study["golden_source_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Golden source differs from the CPU study: {name}")


def build_artifact(
    path: Path,
    root: Path,
    fit: list[Sample],
    study: dict[str, Any],
) -> None:
    pcb2, settings = study["classes"]["pcb2"], study["config"]
    if pcb2["golden_selected_score"] != "max_blob_fraction":
        raise ValueError("PCB2 fusion requires the calibrated golden blob score")
    patch = load_calibration(pcb2["methods"]["larger_calibration"]["calibration"])
    print(f"Fitting {pcb2['backbone']} on the CPU study fit partition", flush=True)
    model = PatchCore(
        FeatureBackbone(pcb2["backbone"], device="cpu"),
        image_size=settings["image_size"],
        coreset_ratio=settings["coreset_ratio"],
        candidate_limit=settings["candidate_limit"],
        batch_size=settings["fit_batch_size"],
        seed=settings["fit_seed"],
    )
    model.fit(read_image(sample.image) for sample in fit)
    cv2.setRNGSeed(settings["fit_seed"])
    golden, info = fit_golden(
        [GoldenSample(sample.image, sample.mask, sample.anomalous) for sample in fit],
        settings["golden_reference_count"],
    )
    if [used.relative_to(root).as_posix() for used in info["used_train_images"]] != pcb2["golden_fit_images"]:
        raise ValueError("Golden fit images differ from the CPU study")
    fusion = GoldenFusion(
        GoldenBlobScore(golden.reference, golden.roi, golden.lower, golden.upper),
        load_calibration(pcb2["golden_normal_calibration"]),
        load_calibration(pcb2["methods"]["golden_fusion"]["calibration"]),
        settings["golden_fusion_weight"],
    )
    require_study_sources(root, study)
    save_artifact(
        path,
        model,
        threshold=patch.review_raw,
        normalization_stats={"percentile": 90.0},
        train_info={
            "dataset": "VisA",
            "class": "pcb2",
            "split": SPLIT_CSV,
            "seed": settings["fit_seed"],
            "fit_normal": len(fit),
            "calibration_normal": patch.count,
            "device": "cpu",
            "study_sha256": hashlib.sha256(STUDY_REPORT.read_bytes()).hexdigest(),
        },
        calibration=patch,
        fusion=fusion,
    )
    print(f"Artifact: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument(
        "--build", action="store_true", help="Rebuild the recipe artifact before verification"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    study = json.loads(STUDY_REPORT.read_text(encoding="utf-8"))
    if study["config"]["device"] != args.device:
        raise ValueError("PCB2 fusion requires the CPU study report")
    require_study_sources(args.root, study)
    split = make_split(args.root, "pcb2")
    pcb2 = study["classes"]["pcb2"]
    if (
        partition_info(split.fit, args.root) != pcb2["split"]["fit"]
        or partition_info(split.test, args.root) != pcb2["split"]["held_out_test"]
    ):
        raise ValueError("The fit or test image partition differs from the CPU study")

    recipe = RecipeManager(ROOT / "configs/recipes").load("visa_pcb2_fusion_demo")
    if recipe.inspectors.anomaly_model is None:
        raise ValueError("The PCB2 recipe needs a fusion artifact")
    path = ROOT / recipe.inspectors.anomaly_model
    if args.build:
        build_artifact(path, args.root, split.fit, study)
    inspectors, _ = build_inspectors(recipe, ROOT)
    if len(inspectors) != 1 or not isinstance(inspector := inspectors[0], AnomalyInspector):
        raise RuntimeError("The PCB2 recipe did not load its anomaly inspector")
    if inspector.fusion is None:
        raise RuntimeError("The PCB2 recipe did not enable golden fusion")
    calibration = inspector.fusion.calibration
    thresholds = (recipe.rules.anomaly_review_threshold, recipe.rules.anomaly_fail_threshold)
    if thresholds != (
        calibration.normalize(calibration.review_raw),
        calibration.normalize(calibration.fail_raw),
    ):
        raise ValueError("The configured PCB2 thresholds differ from the fusion artifact")
    inspector.warmup()
    cv2.setRNGSeed(study["config"]["fit_seed"])
    context = InspectionContext(product_code=recipe.name)
    engine = DecisionEngine()
    confusion = new_confusion()
    system_errors = 0
    for sample in split.test:
        output = inspector.inspect(read_image(sample.image), context)
        verdict = engine.decide([output], recipe.rules, required={"anomaly"}).verdict
        if not output.ok:
            system_errors += 1
            if verdict == Verdict.PASS:
                raise RuntimeError("An inspector error produced PASS")
        confusion["defective" if sample.anomalous else "good"][verdict.value] += 1
    expected = pcb2["methods"]["golden_fusion"]["test"]
    require_study_sources(args.root, study)
    matches = confusion == expected["confusion"] and system_errors == expected["golden_alignment_errors"]
    report = {
        "command": shlex.join(sys.orig_argv),
        "device": str(inspector.model.backbone.device),
        "study": STUDY_REPORT.as_posix(),
        "test_partition": pcb2["split"]["held_out_test"],
        "recipe": recipe.name,
        "recipe_version": recipe.version,
        "artifact": recipe.inspectors.anomaly_model,
        "artifact_version": inspector.version,
        "review_threshold": thresholds[0],
        "fail_threshold": thresholds[1],
        "system_errors": system_errors,
        "matches_study": matches,
        "study_confusion": expected["confusion"],
        **summarize(confusion),
    }
    print(json.dumps(report, indent=2), flush=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not matches:
        raise RuntimeError("The integrated PCB2 verdicts differ from the CPU study")


if __name__ == "__main__":
    main()
