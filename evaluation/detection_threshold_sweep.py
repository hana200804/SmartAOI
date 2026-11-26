"""Choose the detector's operating confidence on the validation split, then report it on test.

A station verdict is image-level: a board is rejected when any detection reaches the
threshold. This script runs the deployed ONNX `DetectorInspector` once per image at a low
confidence, sweeps the threshold, and picks the one with the lowest false-reject rate on
validation good templates while the validation escape rate (defective images with no
detection at all) stays at or below `--max-escape`. The test split is scored only at the
chosen threshold (plus the fixed 0.25 baseline), so test images never influence the choice.

    .venv/bin/python -m evaluation.detection_threshold_sweep \
        --data datasets/processed/deeppcb_yolo/official/data.yaml \
        --onnx models/deeppcb_yolo11n_official.onnx \
        --output evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from core.models import InspectionContext
from evaluation.detection_eval import ImageResult, image_files, load_ground_truth, operating_metrics
from vision.detection.inspector import DetectorInspector
from vision.detection.yolo_onnx import Detection, YoloOnnxDetector
from vision.preprocessing.image_io import load_image

BASELINE_CONF = 0.25
GRID = tuple(round(0.05 * i, 2) for i in range(5, 20))  # 0.25 .. 0.95


def load_split(
    root: Path, split: str, names: tuple[str, ...], predict
) -> tuple[list[ImageResult], list[float]]:
    """Return defective-image rows and, per good template, its highest detection confidence."""
    rows = []
    for path in image_files(root / "images" / split):
        image = load_image(path)
        boxes = load_ground_truth(
            root / "labels" / split / f"{path.stem}.txt", image.shape[1], image.shape[0], len(names)
        )
        rows.append(ImageResult(path.stem, boxes, predict(path, image)))
    negatives_dir = root / "negatives" / split
    if not negatives_dir.is_dir():
        raise FileNotFoundError(f"no good templates for split {split!r}: {negatives_dir}")
    max_conf = [
        max((d.confidence for d in predict(p, load_image(p))), default=0.0)
        for p in image_files(negatives_dir)
    ]
    return rows, max_conf


def point(
    rows: list[ImageResult], neg_max: list[float], names: tuple[str, ...], conf: float
) -> dict[str, Any]:
    """Image-level station view at one threshold (any detection = reject)."""
    defective = [r for r in rows if r.expected]
    escaped = sum(1 for r in defective if not any(d.confidence >= conf for d in r.predicted))
    rejected = sum(1 for c in neg_max if c >= conf)
    op = operating_metrics(rows, names, conf)
    return {
        "conf": conf,
        "defective_images": len(defective),
        "escaped_images": escaped,
        "escape_rate": escaped / len(defective) if defective else None,
        "good_templates": len(neg_max),
        "false_rejects": rejected,
        "false_reject_rate": rejected / len(neg_max) if neg_max else None,
        "box_precision": op["precision"],
        "box_recall": op["recall"],
        "box_f1": op["f1"],
    }


def choose(sweep: list[dict[str, Any]], max_escape: float) -> dict[str, Any] | None:
    ok = [p for p in sweep if p["escape_rate"] is not None and p["escape_rate"] <= max_escape]
    # Lowest false-reject rate; on ties keep the lower (safer) threshold.
    return min(ok, key=lambda p: (p["false_reject_rate"], p["conf"])) if ok else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-escape", type=float, default=0.01, help="Max validation escape rate")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.data.read_text())
    root = args.data.resolve().parent / config.get("path", "")
    names = config["names"]
    names = tuple(names[i] for i in range(len(names))) if isinstance(names, dict) else tuple(names)

    detector = YoloOnnxDetector(
        args.onnx,
        args.imgsz,
        min(GRID[0], BASELINE_CONF),
        args.iou,
        providers=["CPUExecutionProvider"],
        threads=args.threads,
    )
    if detector.names and detector.names != names:
        raise ValueError("ONNX class order differs from the dataset")
    inspector = DetectorInspector(detector)
    class_ids = {name: i for i, name in enumerate(names)}

    def predict(path: Path, image) -> list[Detection]:
        result = inspector.inspect(image, InspectionContext("evaluation", fov_id=path.stem))
        if not result.ok:
            raise RuntimeError(f"{path}: inspector error {result.error_code}: {result.error}")
        return [
            Detection(class_ids[d.defect_type], d.defect_type, d.confidence, d.bbox) for d in result.defects
        ]

    val_rows, val_neg = load_split(root, "val", names, predict)
    sweep = [point(val_rows, val_neg, names, c) for c in GRID]
    chosen = choose(sweep, args.max_escape)
    test_rows, test_neg = load_split(root, "test", names, predict)
    report = {
        "command": sys.argv,
        "data": str(args.data),
        "model": inspector.version,
        "rule": f"min validation false_reject_rate s.t. validation escape_rate <= {args.max_escape}; ties -> lower conf",
        "environment": {"python": platform.python_version(), "onnxruntime": version("onnxruntime")},
        "validation_sweep": sweep,
        "chosen_conf": chosen["conf"] if chosen else None,
        "test": {
            "baseline": point(test_rows, test_neg, names, BASELINE_CONF),
            "chosen": point(test_rows, test_neg, names, chosen["conf"]) if chosen else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    logging.info(
        "chosen conf %s | test baseline %s | test chosen %s",
        report["chosen_conf"],
        report["test"]["baseline"],
        report["test"]["chosen"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
