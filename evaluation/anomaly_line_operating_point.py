"""Calibrate VisA demo recipes on held-out normals and measure their actual verdicts."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import torch
import yaml

from core.decision_engine import DecisionEngine
from core.models import InspectionContext, Verdict
from core.recipe import Recipe
from core.recipe_manager import RecipeManager
from evaluation.anomaly_eval_visa import Sample, prepare_split, read_image
from scripts.download_visa import CLASSES, DEFAULT_ROOT, SPLIT_CSV
from vision.anomaly.artifact import LoadedAnomalyArtifact, read_artifact, save_artifact
from vision.anomaly.backbone import resolve_device
from vision.anomaly.calibration import normal_score_calibration
from vision.anomaly.inspector import AnomalyInspector

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs/recipes"
REPORT = ROOT / "evaluation/reports/anomaly_line_operating_point.json"
MANIFEST = ROOT / "datasets/processed/demo_visa_pcb1/manifest.json"
DEMO_COMMAND = ".venv/bin/python -m app.cli demo --line visa --units 16 --cycle 0.6"
DEMO_UNITS = 16
UNIT_LINE = re.compile(
    r"^\[SIMULATED\] part=\s*(\d+) serial=(\S+) -> (PASS|REVIEW|FAIL)\s+([\d.]+) ms",
    re.MULTILINE,
)


def recipe_name(board: str) -> str:
    return f"visa_{board}_demo"


def split(root: Path, board: str, artifact: LoadedAnomalyArtifact) -> tuple[list[Sample], list[Sample]]:
    info = artifact.train_info
    if (
        info.get("dataset") != "VisA"
        or info.get("class") != board
        or info.get("split") != SPLIT_CSV
        or info.get("limit") is not None
        or not isinstance(info.get("seed"), int)
    ):
        raise ValueError(f"{board}: expected a full official-split VisA artifact")
    fit, calibration, test = prepare_split(
        argparse.Namespace(root=root, seed=info["seed"], limit=None), board
    )
    if len(fit) != info.get("fit_normal") or len(calibration) != info.get("calibration_normal"):
        raise ValueError(f"{board}: artifact does not match the fit/calibration split")
    return calibration, test


def calibrate(root: Path, device: torch.device) -> None:
    """Publish the policy for all classes before any test inference."""
    template = yaml.safe_load((RECIPES / "visa_pcb1_demo.yaml").read_text())
    with TemporaryDirectory(prefix=".visa-operating-point-", dir=ROOT) as staging:
        staged_files: list[tuple[Path, Path]] = []
        for board in CLASSES:
            model_path = Path(f"models/patchcore_visa_{board}.pt")
            artifact = read_artifact(ROOT / model_path, device)
            calibration, _ = split(root, board, artifact)
            scores = [artifact.model.predict(read_image(sample.image))[0] for sample in calibration]
            stats = normal_score_calibration(scores)
            fail = stats.normalize(stats.fail_raw)
            name = recipe_name(board)
            payload = {
                **template,
                "name": name,
                "version": "1.1.0",
                "description": f"Demo kiểm tra bất thường trên bo đã gắn linh kiện VisA {board.upper()}.",
                "inspectors": {**template["inspectors"], "anomaly_model": model_path.as_posix()},
                "rules": {
                    **template["rules"],
                    "anomaly_review_threshold": stats.normalize(stats.review_raw),
                    "anomaly_fail_threshold": fail,
                    "fail_confidence": fail,
                },
            }
            Recipe.model_validate(payload)
            staged_recipe = Path(staging) / f"{name}.yaml"
            staged_recipe.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
            staged_artifact = save_artifact(
                Path(staging) / model_path.name,
                artifact.model,
                threshold=stats.review_raw,
                normalization_stats={"percentile": 90.0, "mean_raw": sum(scores) / len(scores)},
                train_info=artifact.train_info,
                calibration=stats,
            )
            staged_files.extend(
                ((staged_artifact, ROOT / model_path), (staged_recipe, RECIPES / staged_recipe.name))
            )
            print(
                f"{board}: {len(scores)} held-out normals, review={stats.review_raw:.9g}, fail={stats.fail_raw:.9g}, normalized_fail={fail:.9g}",
                flush=True,
            )
            del artifact
        for source, destination in staged_files:
            source.replace(destination)


def new_confusion() -> dict[str, dict[str, int]]:
    return {label: {verdict.value: 0 for verdict in Verdict} for label in ("good", "defective")}


def summarize(confusion: dict[str, dict[str, int]]) -> dict[str, Any]:
    good, defective = confusion["good"], confusion["defective"]
    total = sum(good.values()) + sum(defective.values())
    reviewed = good["REVIEW"] + defective["REVIEW"]
    return {
        "confusion": confusion,
        "units": total,
        "escape_rate": defective["PASS"] / sum(defective.values()),
        "false_reject_rate": good["FAIL"] / sum(good.values()),
        "review_rate": reviewed / total,
        "first_pass_auto_decision_rate": (total - reviewed) / total,
    }


def evaluate_board(root: Path, board: str, device: torch.device) -> dict[str, Any]:
    recipe = RecipeManager(RECIPES).load(recipe_name(board))
    config = recipe.inspectors
    model_path = config.anomaly_model
    if not config.anomaly or not model_path or config.golden or config.detector or config.ocr:
        raise ValueError(f"{board}: expected an anomaly-only recipe with an artifact path")
    if recipe.alignment != "none" or recipe.rois or recipe.rules.require_serial:
        raise ValueError(f"{board}: expected prediction without alignment, ROIs or a required serial")
    artifact = read_artifact(ROOT / model_path, device)
    stats = artifact.calibration
    if stats is None:
        raise ValueError(f"{board}: calibrate the artifact before test evaluation")
    expected = (stats.normalize(stats.review_raw), stats.normalize(stats.fail_raw))
    rules = recipe.rules
    if (
        expected != (rules.anomaly_review_threshold, rules.anomaly_fail_threshold)
        or rules.fail_confidence != expected[1]
    ):
        raise ValueError(f"{board}: recipe thresholds do not match held-out normal calibration")
    calibration, test = split(root, board, artifact)
    if stats.count != len(calibration):
        raise ValueError(f"{board}: calibration sample count does not match the official split")
    inspector = AnomalyInspector(artifact.model, artifact.threshold, artifact.version, calibration=stats)
    inspector.warmup()
    engine = DecisionEngine()
    confusion = new_confusion()
    system_errors = 0
    for sample in test:
        context = InspectionContext(product_code=recipe.name)
        output = inspector.inspect(read_image(sample.image), context)
        decision = engine.decide([output], rules, required={inspector.name})
        system_errors += int(not output.ok or bool(decision.error_code))
        confusion["defective" if sample.anomalous else "good"][decision.verdict.value] += 1
    return {
        **summarize(confusion),
        "system_errors": system_errors,
        "recipe": recipe.name,
        "recipe_version": recipe.version,
        "artifact": model_path,
        "artifact_version": artifact.version,
        "calibration": {
            **asdict(stats),
            "fail_raw": stats.fail_raw,
            "review_normalized": expected[0],
            "fail_normalized": expected[1],
            "defect_fail_confidence": rules.fail_confidence,
            "seed": artifact.train_info["seed"],
        },
    }


def read_demo(log: Path) -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text())
    truth = {item["serial_number"]: item["ground_truth"]["label"] for item in manifest["items"]}
    text = log.read_text()
    matches = UNIT_LINE.findall(text)
    if len(matches) != DEMO_UNITS or len({row[0] for row in matches}) != DEMO_UNITS:
        raise ValueError(f"Expected {DEMO_UNITS} distinct completed simulated units in {log}")
    start = re.search(r"^\{", text, re.MULTILINE)
    if start is None:
        raise ValueError(f"No CLI summary in {log}")
    summary, _ = json.JSONDecoder().raw_decode(text[start.start() :])
    confusion = new_confusion()
    units = []
    for part, serial, verdict, elapsed in matches:
        label = truth[serial]
        confusion[label][verdict] += 1
        units.append(
            {
                "part": int(part),
                "serial": serial,
                "truth": label,
                "verdict": verdict,
                "elapsed_ms": float(elapsed),
            }
        )
    for verdict in Verdict:
        count = sum(row[verdict.value] for row in confusion.values())
        if count != summary["verdicts"].get(verdict.value, 0):
            raise ValueError("Demo unit lines do not match CLI verdict totals")
    if summary["units"] != DEMO_UNITS:
        raise ValueError("CLI summary does not contain the expected demo unit count")
    return {
        **summarize(confusion),
        "command": DEMO_COMMAND,
        "simulated": True,
        "manifest": MANIFEST.relative_to(ROOT).as_posix(),
        "unit_results": units,
        "cli_summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=REPORT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--calibrate", action="store_true", help="Calibrate artifacts and recipes without scoring test images"
    )
    mode.add_argument("--demo-log", type=Path, help="Add the CLI demo joined to its manifest labels")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    device = resolve_device(args.device)
    if args.calibrate:
        calibrate(args.root, device)
        return
    report = {
        "command": shlex.join(
            [sys.executable, "-m", "evaluation.anomaly_line_operating_point", *sys.argv[1:]]
        ),
        "dataset": "VisA official split_csv/1cls.csv",
        "calibration_source": "held-out train normals only",
        "normalization": "sigmoid((score - p90) / robust_scale)",
        "threshold_policy": {
            "review_normal_percentile": 90,
            "fail_normal_percentile": 99,
            "fail_margin_scales": 0.5,
        },
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "simulated": True,
        "classes": {},
    }
    for board in CLASSES:
        result = evaluate_board(args.root, board, device)
        report["classes"][board] = result
        print(f"{board}: {result['confusion']}", flush=True)
    if args.demo_log is not None:
        report["demo"] = read_demo(args.demo_log)
        print(f"demo: {report['demo']['confusion']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
