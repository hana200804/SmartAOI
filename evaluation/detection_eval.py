"""Evaluate the deployed detector on annotated test images and good templates."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from math import ceil, floor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from core.models import BBox, InspectionContext
from evaluation.common_metrics import DetectionCounts, box_iou, match_boxes
from training.torch_comparison import TorchComparisonDetector
from training.train_yolo import data_info
from vision.detection.classes import make_composite
from vision.detection.inspector import DetectorInspector, load_detector
from vision.detection.tiling import predict_tiled
from vision.detection.yolo_onnx import Detection, RawYoloDetector, YoloOnnxDetector
from vision.golden.library import GoldenLibrary
from vision.preprocessing.image_io import load_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
AP_THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))


@dataclass(frozen=True)
class ImageResult:
    key: str
    expected: list[tuple[int, BBox]]
    predicted: list[Detection]


def image_files(directory: Path) -> list[Path]:
    return sorted(file for file in directory.iterdir() if file.suffix.lower() in IMAGE_SUFFIXES)


def data_paths(data: Path) -> tuple[Path, Path, tuple[str, ...]]:
    config = yaml.safe_load(data.read_text())
    root = data.resolve().parent / config.get("path", "")
    names = config["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    return root, root / config["test"], tuple(names)


def load_ground_truth(path: Path, width: int, height: int, nc: int) -> list[tuple[int, BBox]]:
    expected = []
    for row in path.read_text().splitlines():
        kind, *values = row.split()
        cx, cy, w, h = map(float, values)
        # Keep the original integral DeepPCB box, and cover fractional LabelMe bounds.
        epsilon = 1e-6
        x1, x2 = floor((cx - w / 2) * width + epsilon), ceil((cx + w / 2) * width - epsilon)
        y1, y2 = floor((cy - h / 2) * height + epsilon), ceil((cy + h / 2) * height - epsilon)
        if not (0 <= int(kind) < nc and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid test label in {path}: {row}")
        expected.append((int(kind), BBox(x1, y1, x2 - x1, y2 - y1)))
    return expected


def operating_metrics(rows: list[ImageResult], names: tuple[str, ...], conf: float) -> dict[str, Any]:
    nc = len(names)
    matrix = np.zeros((nc + 1, nc + 1), dtype=int)
    counts = DetectionCounts()
    localization = DetectionCounts()
    localized_images = 0
    class_counts = [DetectionCounts() for _ in names]
    defective = caught = any_prediction = 0
    misses, substitutions, false_alarms = [], [], []
    for row in rows:
        predicted = sorted(
            (det for det in row.predicted if det.confidence >= conf), key=lambda d: -d.confidence
        )
        expected = row.expected
        localization_matches = match_boxes([det.bbox for det in predicted], [box for _, box in expected])
        localization.add(len(predicted), len(expected), len(localization_matches))
        localized_images += bool(localization_matches)
        matched_truth: set[int] = set()
        for det in predicted:
            overlap, index = max(
                (
                    (box_iou(det.bbox, truth), idx)
                    for idx, (kind, truth) in enumerate(expected)
                    if kind == det.class_id and idx not in matched_truth
                ),
                default=(0.0, -1),
            )
            if overlap >= 0.5:
                matched_truth.add(index)
        counts.add(len(predicted), len(expected), len(matched_truth))
        for kind, entry in enumerate(class_counts):
            entry.add(
                sum(det.class_id == kind for det in predicted),
                sum(label == kind for label, _ in expected),
                sum(expected[index][0] == kind for index in matched_truth),
            )
        if expected:
            defective += 1
            caught += bool(matched_truth)
            any_prediction += bool(predicted)
            if not matched_truth and len(misses) < 5:
                misses.append(
                    {
                        "image": row.key,
                        "expected": [names[i] for i, _ in expected],
                        "predicted": [det.class_name for det in predicted],
                    }
                )
        overlaps = [
            (box_iou(det.bbox, truth), p, g)
            for p, det in enumerate(predicted)
            for g, (_, truth) in enumerate(expected)
        ]
        used_pred, used_truth = set(), set()
        for overlap, p, g in sorted(overlaps, reverse=True):
            if overlap < 0.5:
                break
            if p in used_pred or g in used_truth:
                continue
            used_pred.add(p)
            used_truth.add(g)
            truth_kind, detected_kind = expected[g][0], predicted[p].class_id
            matrix[truth_kind, detected_kind] += 1
            if truth_kind != detected_kind and len(substitutions) < 5:
                substitutions.append(
                    {
                        "image": row.key,
                        "expected": names[truth_kind],
                        "predicted": names[detected_kind],
                        "iou": overlap,
                        "confidence": predicted[p].confidence,
                    }
                )
        for p, det in enumerate(predicted):
            if p not in used_pred:
                matrix[nc, det.class_id] += 1
                if len(false_alarms) < 5:
                    false_alarms.append(
                        {"image": row.key, "class": det.class_name, "confidence": det.confidence}
                    )
        for g, (kind, _) in enumerate(expected):
            if g not in used_truth:
                matrix[kind, nc] += 1
    return {
        **counts.metrics(),
        "per_class": {name: entry.metrics() for name, entry in zip(names, class_counts, strict=True)},
        "golden_comparison_localization": {
            "strict_iou_above": 0.33,
            **localization.metrics(),
            "localized_images": localized_images,
            "localized_image_rate": localized_images / defective if defective else None,
        },
        "confusion_matrix": {
            "rows": "truth",
            "columns": "prediction",
            "labels": [*names, "background"],
            "values": matrix.tolist(),
        },
        "image_level": {
            "defective_images": defective,
            "images_with_correct_detection": caught,
            "images_with_any_prediction": any_prediction,
            "detection_rate": caught / defective if defective else None,
            "missed_image_rate": 1 - caught / defective if defective else None,
            "missed_defect_rate": counts.fn / (counts.tp + counts.fn) if defective else None,
        },
        "error_examples": {
            "missed_images": misses,
            "class_substitutions": substitutions,
            "unmatched_predictions": false_alarms,
        },
    }


def average_precision(rows: list[ImageResult], names: tuple[str, ...]) -> dict[str, Any]:
    """Compute score-ranked 101-point AP at each IoU, excluding absent GT classes."""
    output = {}
    for kind, name in enumerate(names):
        truth = [[box for label, box in row.expected if label == kind] for row in rows]
        count = sum(map(len, truth))
        if not count:
            output[name] = {"instances": 0, "ap50": None, "ap50_95": None}
            continue
        predictions = sorted(
            ((idx, det) for idx, row in enumerate(rows) for det in row.predicted if det.class_id == kind),
            key=lambda entry: -entry[1].confidence,
        )
        ranked = [(idx, np.array([box_iou(det.bbox, box) for box in truth[idx]])) for idx, det in predictions]
        scores = []
        for threshold in AP_THRESHOLDS:
            matched: dict[int, set[int]] = defaultdict(set)
            hits = []
            for idx, overlaps in ranked:
                overlap, chosen = max(
                    ((value, pos) for pos, value in enumerate(overlaps) if pos not in matched[idx]),
                    default=(0.0, -1),
                )
                hits.append(overlap >= threshold)
                if hits[-1]:
                    matched[idx].add(chosen)
            tp = np.cumsum(hits)
            recall = tp / count
            precision = tp / np.arange(1, len(tp) + 1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            indexes = np.searchsorted(recall, np.linspace(0, 1, 101))
            scores.append(float(np.append(envelope, 0.0)[indexes].mean()))
        output[name] = {"instances": count, "ap50": scores[0], "ap50_95": float(np.mean(scores))}
    present = [item for item in output.values() if item["instances"]]
    return {
        "map50": float(np.mean([item["ap50"] for item in present])) if present else None,
        "map50_95": float(np.mean([item["ap50_95"] for item in present])) if present else None,
        "per_class": output,
    }


def score_dataset(
    args: argparse.Namespace,
    root: Path,
    paths: list[Path],
    names: tuple[str, ...],
    predict: Callable[[Path, np.ndarray, bool], list[Detection]],
) -> dict[str, Any]:
    rows = []
    for path in paths:
        image = load_image(path)
        label_file = root / "labels" / "test" / f"{path.stem}.txt"
        boxes = load_ground_truth(label_file, image.shape[1], image.shape[0], len(names))
        rows.append(ImageResult(path.stem, boxes, predict(path, image, False)))
    negatives_dir = root / "negatives" / "test"
    negatives = image_files(negatives_dir) if negatives_dir.is_dir() else []
    rejected, examples = 0, []
    for path in negatives:
        detections = predict(path, load_image(path), True)
        accepted = [det for det in detections if det.confidence >= args.conf]
        if accepted:
            rejected += 1
            if len(examples) < 5:
                examples.append(
                    {
                        "image": path.stem,
                        "prediction": accepted[0].class_name,
                        "confidence": accepted[0].confidence,
                    }
                )
    return {
        "ap": average_precision(rows, names),
        "operating": operating_metrics(rows, names, args.conf),
        "negative_templates": {
            "images": len(negatives),
            "rejected": rejected,
            "false_reject_rate": rejected / len(negatives) if negatives else None,
            "examples": examples,
        },
    }


def inspector_evaluation(
    detector: RawYoloDetector,
    args: argparse.Namespace,
    root: Path,
    paths: list[Path],
    names: tuple[str, ...],
) -> dict[str, Any]:
    golden = (
        GoldenLibrary(library_dir=root / "negatives" / "test") if args.input_mode == "composite" else None
    )
    if detector.input_mode != args.input_mode or (detector.names and detector.names != names):
        raise ValueError("Detector input mode or class order differs from the evaluation dataset")
    inspector = DetectorInspector(detector, tile=args.tile, golden=golden)
    # Run the Inspector at low confidence once. Lower scores cannot suppress higher ones in NMS.
    class_ids = {name: i for i, name in enumerate(names)}

    def predict(path: Path, image: np.ndarray, is_negative: bool) -> list[Detection]:
        result = inspector.inspect(image, InspectionContext("evaluation", fov_id=path.stem))
        if not result.ok:
            raise RuntimeError(f"{path}: inspector error {result.error_code}: {result.error}")
        return [
            Detection(class_ids[item.defect_type], item.defect_type, item.confidence, item.bbox)
            for item in result.defects
        ]

    if golden:
        paths = [root / "raw_test" / "test" / path.with_suffix(".jpg").name for path in paths]
    return {
        "model": inspector.version,
        "backend": detector.backend,
        "device": detector.device,
        **score_dataset(args, root, paths, names, predict),
    }


def onnx_evaluation(
    args: argparse.Namespace, root: Path, paths: list[Path], names: tuple[str, ...]
) -> dict[str, Any]:
    detector = YoloOnnxDetector(args.onnx, args.imgsz, args.ap_conf, args.iou, threads=args.threads)
    return {
        "providers": detector.session.get_providers(),
        **inspector_evaluation(detector, args, root, paths, names),
    }


def cuda_evaluation(
    args: argparse.Namespace, root: Path, paths: list[Path], names: tuple[str, ...]
) -> dict[str, Any]:
    import torch

    torch.set_num_threads(args.threads)
    detector = load_detector(
        args.onnx,
        backend="cuda",
        checkpoint=args.pt,
        imgsz=args.imgsz,
        conf=args.ap_conf,
        iou=args.iou,
        threads=args.threads,
    )
    if detector.backend != "pytorch" or not detector.device.startswith("cuda:"):
        raise RuntimeError("CUDA inspector evaluation requires an active CUDA backend")
    return {
        "weights": str(detector.model_path),
        "gpu": torch.cuda.get_device_name(detector.device),
        "torch": version("torch"),
        "ultralytics": version("ultralytics"),
        **inspector_evaluation(detector, args, root, paths, names),
    }


def pytorch_evaluation(
    args: argparse.Namespace, root: Path, paths: list[Path], names: tuple[str, ...]
) -> dict:
    detector = TorchComparisonDetector(
        args.pt, args.imgsz, args.ap_conf, args.iou, args.pt_device, args.threads
    )
    if detector.names != names:
        raise ValueError("PyTorch class order differs from the evaluation dataset")

    def predict(path: Path, image: np.ndarray, is_negative: bool) -> list[Detection]:
        if is_negative and args.input_mode == "composite":
            image = make_composite(image, image)
        if args.tile is not None:
            return predict_tiled(detector, image, args.tile)
        return detector.predict(image)

    return {
        "weights": str(args.pt),
        "device": str(detector.device),
        **score_dataset(args, root, paths, names, predict),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--pt", type=Path)
    parser.add_argument("--pt-device", default="cpu")
    parser.add_argument("--cuda-inspector", action="store_true", help="Evaluate the deployed CUDA inspector")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--tile", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.ap_conf <= args.conf <= 1:
        parser.error("Expected 0 <= --ap-conf <= --conf <= 1")
    cv2.setNumThreads(1)
    root, directory, names = data_paths(args.data)
    info = data_info(args.data)
    args.input_mode = info["input_mode"]
    paths = image_files(directory)
    if not paths:
        raise ValueError(f"No test images in {directory}")
    run_config = Path("runs/detect") / args.onnx.stem / "smartaoi_config.json"
    training = json.loads(run_config.read_text()) if run_config.is_file() else None
    report = {
        "command": [sys.executable, "-m", "evaluation.detection_eval", *sys.argv[1:]],
        "data": str(args.data),
        "dataset": info,
        "training_run": training,
        "test_images": len(paths),
        "arguments": {
            "imgsz": args.imgsz,
            "operating_conf": args.conf,
            "ap_min_conf": args.ap_conf,
            "nms_iou": args.iou,
            "operating_match_iou_min": 0.5,
            "tile": args.tile,
            "threads": args.threads,
        },
        "environment": {"python": platform.python_version(), "onnxruntime": version("onnxruntime")},
        "onnx_inspector": onnx_evaluation(args, root, paths, names),
    }
    if args.cuda_inspector:
        cuda = report["cuda_inspector"] = cuda_evaluation(args, root, paths, names)
        onnx = report["onnx_inspector"]
        report["cuda_minus_onnx"] = {
            metric: cuda["ap"][metric] - onnx["ap"][metric] for metric in ("map50", "map50_95")
        }
        logging.info(
            "CUDA mAP50=%.8f mAP50:95=%.8f delta mAP50=%+.8f",
            cuda["ap"]["map50"],
            cuda["ap"]["map50_95"],
            report["cuda_minus_onnx"]["map50"],
        )
    elif args.pt:
        report["pytorch_comparison"] = pytorch_evaluation(args, root, paths, names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    onnx = report["onnx_inspector"]
    logging.info(
        "ONNX mAP50=%.4f mAP50:95=%.4f P=%.4f R=%.4f F1=%.4f images=%s negative_templates=%s → %s",
        onnx["ap"]["map50"],
        onnx["ap"]["map50_95"],
        onnx["operating"]["precision"],
        onnx["operating"]["recall"],
        onnx["operating"]["f1"],
        onnx["operating"]["image_level"],
        onnx["negative_templates"],
        args.output,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
