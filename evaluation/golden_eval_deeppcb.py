"""Tune Golden Sample on DeepPCB trainval and evaluate the locked parameters on test."""

import argparse
import json
import logging
import os
import platform
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from core.errors import AlignmentError, ErrorCode
from core.models import BBox, Defect, InspectionContext, InspectorOutput
from evaluation.common_metrics import DetectionCounts, box_iou, distribution, match_boxes
from vision.alignment.registration import AlignmentMethod, align
from vision.golden.inspector import GoldenSampleInspector
from vision.golden.library import GoldenLibrary
from vision.preprocessing.image_io import load_image

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/raw/deeppcb/PCBData"
IOU_THRESHOLD = 0.33
CLASS_NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pin-hole"}
MISSING, EXTRA = "missing_material", "extra_material"
POLARITY = {1: MISSING, 2: EXTRA, 3: MISSING, 4: EXTRA, 5: EXTRA, 6: MISSING}
SEED = 1234
CORNER_LIMIT_PX = 1.5
PROBE_SAMPLES = 100
CONTEXT = InspectionContext("DEEPPCB")


@dataclass(frozen=True)
class DeepPCBPair:
    image: Path
    golden: Path
    annotation: Path


@dataclass(frozen=True)
class Parameters:
    diff_threshold: int
    edge_tolerance_px: int
    min_defect_area_px: int
    morph_kernel: int
    ssim_threshold: float = 0.80


def read_split(root: Path, split: str, limit: int | None = None) -> list[DeepPCBPair]:
    path = root / f"{split}.txt"
    rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = []
    for image_name, annotation in rows[:limit]:
        image = root / image_name
        pairs.append(
            DeepPCBPair(
                image.with_name(f"{image.stem}_test.jpg"),
                image.with_name(f"{image.stem}_temp.jpg"),
                root / annotation,
            )
        )
    if not pairs:
        raise ValueError(f"No DeepPCB pairs listed in {path}")
    return pairs


def read_annotations(path: Path) -> list[tuple[BBox, int]]:
    annotations = []
    for row in path.read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        x1, y1, x2, y2, class_id = map(int, row.replace(",", " ").split())
        if x2 <= x1 or y2 <= y1 or class_id not in CLASS_NAMES:
            raise ValueError(f"Invalid DeepPCB annotation in {path}: {row}")
        annotations.append((BBox(x1, y1, x2 - x1, y2 - y1), class_id))
    return annotations


def _inspect_pair(
    image: np.ndarray,
    library: GoldenLibrary,
    config: Parameters,
    path: Path,
    alignment: AlignmentMethod = "none",
) -> InspectorOutput:
    output = GoldenSampleInspector(library, [], alignment, **asdict(config)).inspect(image, CONTEXT)
    if not output.ok and (alignment == "none" or output.error_code != ErrorCode.ALIGNMENT_FAILED):
        raise RuntimeError(f"Inspection failed ({output.error_code}) for {path}: {output.error}")
    return output


def expand_box(box: BBox, minimum: int) -> BBox:
    """Expand a scoring copy about its center, rounding the origin to integer pixels."""
    width, height = max(box.w, minimum), max(box.h, minimum)
    return BBox(box.x - (width - box.w) // 2, box.y - (height - box.h) // 2, width, height)


def center_hits(predicted: list[BBox], expected: list[BBox]) -> tuple[int, int]:
    """Count distinct GT boxes hit and predictions whose center hits any GT."""
    hit_gt = set()
    hit_predictions = 0
    for box in predicted:
        x, y = box.x + box.w / 2, box.y + box.h / 2
        matches = [i for i, gt in enumerate(expected) if gt.x <= x < gt.x + gt.w and gt.y <= y < gt.y + gt.h]
        hit_gt.update(matches)
        hit_predictions += bool(matches)
    return len(hit_gt), hit_predictions


def tune(pairs: list[DeepPCBPair]) -> tuple[Parameters, int, dict[str, Any]]:
    candidates = [Parameters(*values) for values in product((40, 95), (0, 2), (6, 16), (1, 3))]
    truths = [[box for box, _ in read_annotations(pair.annotation)] for pair in pairs]
    sizes = [(box.w, box.h) for truth in truths for box in truth]
    median_w, median_h = np.median(sizes, axis=0).tolist()
    minimums = sorted({max(1, round(min(median_w, median_h) * factor)) for factor in (0.6, 0.8, 0.9, 1, 1.2)})
    logger.info(
        "Tuning on %d trainval pairs. Grid: %s; minimum box candidates: %s", len(pairs), candidates, minimums
    )
    strict = [DetectionCounts() for _ in candidates]
    expanded = [[DetectionCounts() for _ in minimums] for _ in candidates]
    for pair, expected in zip(pairs, truths, strict=True):
        reference = GoldenLibrary(pair.golden)
        image = load_image(pair.image)
        for config, tight_count, box_counts in zip(candidates, strict, expanded, strict=True):
            output = _inspect_pair(image, reference, config, pair.image)
            predicted = [defect.bbox for defect in output.defects]
            tight_count.add(
                len(predicted), len(expected), len(match_boxes(predicted, expected, IOU_THRESHOLD))
            )
            for minimum, count in zip(minimums, box_counts, strict=True):
                boxes = [expand_box(box, minimum) for box in predicted]
                count.add(len(boxes), len(expected), len(match_boxes(boxes, expected, IOU_THRESHOLD)))
    rows = [
        (config, minimum, score)
        for config, scores in zip(candidates, expanded, strict=True)
        for minimum, score in zip(minimums, scores, strict=True)
    ]
    config, minimum, winner = max(rows, key=lambda row: (row[2].f1, -row[2].fp, -row[1]))
    logger.info(
        "Locked from trainval: %s; minimum box: %d; convention metrics: %s", config, minimum, winner.metrics()
    )
    return (
        config,
        minimum,
        {
            "split": "trainval",
            "alignment": "none",
            "target": "convention-matched F1; ties prefer fewer FP then smaller minimum box",
            "ground_truth_box_median_wh_px": [median_w, median_h],
            "strict_grid": [
                {"params": asdict(params), **count.metrics()}
                for params, count in zip(candidates, strict, strict=True)
            ],
            "convention_matched_grid": [
                {"params": asdict(params), "minimum_box_px": size, **count.metrics()}
                for params, size, count in rows
            ],
            "selected_metrics": winner.metrics(),
        },
    )


def _record_examples(
    examples: dict[str, dict[str, Any]],
    path: Path,
    dataset: Path,
    findings: list[Defect],
    truth: list[tuple[BBox, int]],
    matches: list[tuple[int, int]],
) -> None:
    matched_predictions = {pred_idx for pred_idx, _ in matches}
    matched_annotations = {gt_idx for _, gt_idx in matches}
    missed = [
        (box, CLASS_NAMES[label]) for i, (box, label) in enumerate(truth) if i not in matched_annotations
    ]
    false_positives = [finding for i, finding in enumerate(findings) if i not in matched_predictions]
    wrong_polarity = [
        (pred_idx, gt_idx)
        for pred_idx, gt_idx in matches
        if findings[pred_idx].defect_type != POLARITY[truth[gt_idx][1]]
    ]
    image = str(path.relative_to(dataset))
    if len(missed) > examples.get("missed", {}).get("count", 0):
        box, label = missed[0]
        examples["missed"] = {
            "image": image,
            "count": len(missed),
            "example": {"label": label, "box": box.to_dict()},
            "best_iou": max((box_iou(box, finding.bbox) for finding in findings), default=0.0),
        }
    if len(false_positives) > examples.get("false_positives", {}).get("count", 0):
        finding = false_positives[0]
        examples["false_positives"] = {
            "image": image,
            "count": len(false_positives),
            "example": finding.to_dict(),
            "best_iou": max((box_iou(finding.bbox, box) for box, _ in truth), default=0.0),
        }
    if len(wrong_polarity) > examples.get("wrong_polarity", {}).get("count", 0):
        pred_idx, gt_idx = wrong_polarity[0]
        box, class_id = truth[gt_idx]
        examples["wrong_polarity"] = {
            "image": image,
            "count": len(wrong_polarity),
            "expected": {
                "label": CLASS_NAMES[class_id],
                "polarity": POLARITY[class_id],
                "box": box.to_dict(),
            },
            "prediction": findings[pred_idx].to_dict(),
            "iou": box_iou(findings[pred_idx].bbox, box),
        }


@dataclass
class BoxScores:
    agnostic: DetectionCounts = field(default_factory=DetectionCounts)
    polarity: dict[str, DetectionCounts] = field(
        default_factory=lambda: {MISSING: DetectionCounts(), EXTRA: DetectionCounts()}
    )
    localized: Counter[int] = field(default_factory=Counter)
    localized_boards: int = 0

    def add(
        self, boxes: list[BBox], findings: list[Defect], truth: list[tuple[BBox, int]]
    ) -> list[tuple[int, int]]:
        matches = match_boxes(boxes, [box for box, _ in truth], IOU_THRESHOLD)
        self.agnostic.add(len(boxes), len(truth), len(matches))
        self.localized.update(truth[gt_idx][1] for _, gt_idx in matches)
        self.localized_boards += bool(matches)
        for polarity, count in self.polarity.items():
            pred_group = [
                box for box, finding in zip(boxes, findings, strict=True) if finding.defect_type == polarity
            ]
            gt_group = [box for box, label in truth if POLARITY[label] == polarity]
            count.add(len(pred_group), len(gt_group), len(match_boxes(pred_group, gt_group, IOU_THRESHOLD)))
        return matches

    def report(self, totals: Counter[int], positive_boards: int) -> dict[str, Any]:
        return {
            "class_agnostic": self.agnostic.metrics(),
            "per_polarity": {key: count.metrics() for key, count in self.polarity.items()},
            "per_original_class_localization_recall": {
                name: {
                    "matched": self.localized[class_id],
                    "total": totals[class_id],
                    "recall": self.localized[class_id] / totals[class_id] if totals[class_id] else None,
                }
                for class_id, name in CLASS_NAMES.items()
            },
            "localized_defect_boards": self.localized_boards,
            "localized_board_rate": self.localized_boards / positive_boards if positive_boards else None,
        }


def evaluate(pairs: list[DeepPCBPair], config: Parameters, minimum: int, dataset: Path) -> dict[str, Any]:
    """Visit each held-out pair once and score the two alignment modes on identical inputs."""
    logger.info("Evaluating locked configuration on %d test pairs in both alignment modes", len(pairs))
    strict = {"none": BoxScores(), "orb": BoxScores()}
    convention = {"none": BoxScores(), "orb": BoxScores()}
    totals: Counter[int] = Counter()
    centers = {"none": Counter(), "orb": Counter()}
    detected_boards: Counter[str] = Counter()
    escaped_boards: Counter[str] = Counter()
    positive_boards = 0
    elapsed_ms = []
    orb_elapsed_ms = []
    examples: dict[str, dict[str, dict[str, Any]]] = {"none": {}, "orb": {}}
    methods: Counter[str] = Counter()
    alignment_rejections: Counter[str] = Counter()
    for pair in pairs:
        image = load_image(pair.image)
        truth = read_annotations(pair.annotation)
        expected = [box for box, _ in truth]
        totals.update(label for _, label in truth)
        positive_boards += bool(truth)
        for mode in ("none", "orb"):
            # A fresh library per mode gives both latency distributions the same cold-cache scope.
            output = _inspect_pair(image, GoldenLibrary(pair.golden), config, pair.image, mode)
            if mode == "none":
                elapsed_ms.append(output.elapsed_ms)
            else:
                orb_elapsed_ms.append(output.elapsed_ms)
                if output.ok:
                    methods[output.extra["alignment"]["method"]] += 1
                else:
                    alignment_rejections[output.error or "Unknown alignment failure"] += 1
            findings = output.defects
            boxes = [finding.bbox for finding in findings]
            detected_boards[mode] += bool(truth and boxes)
            escaped_boards[mode] += bool(truth and output.ok and not boxes)
            matches = strict[mode].add(boxes, findings, truth)
            convention[mode].add([expand_box(box, minimum) for box in boxes], findings, truth)
            hit_gt, hit_predictions = center_hits(boxes, expected)
            centers[mode].update(gt_hit=hit_gt, predictions_hit=hit_predictions, predictions=len(boxes))
            _record_examples(examples[mode], pair.image, dataset, findings, truth, matches)

    annotation_count = totals.total()
    return {
        mode: {
            "strict": strict[mode].report(totals, positive_boards),
            "convention_matched": {
                "minimum_box_px": minimum,
                **convention[mode].report(totals, positive_boards),
            },
            "localization_hit_rate": {
                **centers[mode],
                "ground_truth": annotation_count,
                "ground_truth_with_detection_center_rate": (
                    centers[mode]["gt_hit"] / annotation_count if annotation_count else None
                ),
                "detection_centers_inside_ground_truth_rate": (
                    centers[mode]["predictions_hit"] / centers[mode]["predictions"]
                    if centers[mode]["predictions"]
                    else None
                ),
            },
            "defect_boards": positive_boards,
            "predicted_defect_boards": detected_boards[mode],
            "defect_boards_cleared_without_findings": escaped_boards[mode],
            "board_detected_rate": detected_boards[mode] / positive_boards if positive_boards else None,
            "alignment_methods": dict(methods) if mode == "orb" else {"none": len(pairs)},
            "alignment_rejections": alignment_rejections.total() if mode == "orb" else 0,
            "alignment_rejection_reasons": dict(alignment_rejections) if mode == "orb" else {},
            "inspector_latency_ms": distribution(latency),
            "strict_failure_cases": examples[mode],
        }
        for mode, latency in (("none", elapsed_ms), ("orb", orb_elapsed_ms))
    }


def _shifted(
    golden: np.ndarray, rng: np.random.Generator, rotation_deg: float, shift_px: float, scale_delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = golden.shape[:2]
    angle = rng.uniform(-rotation_deg, rotation_deg)
    scale = rng.uniform(1 - scale_delta, 1 + scale_delta)
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    affine[:, 2] += rng.uniform(-shift_px, shift_px, size=2)
    warped = cv2.warpAffine(golden, affine, (width, height))
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    return warped, corners, cv2.transform(corners, affine)


def synthetic_probes(pairs: list[DeepPCBPair], config: Parameters) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(pairs), size=min(PROBE_SAMPLES, len(pairs)), replace=False)
    mean_errors, max_errors = [], []
    methods: Counter[str] = Counter()
    successes_by_method: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    observations = []
    alignment_rejected = 0
    good_configs = {"selected": config, "no_edge_tolerance": replace(config, edge_tolerance_px=0)}
    good_findings: Counter[str] = Counter()
    good_errors: dict[str, Counter[int]] = {key: Counter() for key in good_configs}
    suppressed_false_findings = 0
    logger.info("Running synthetic perturbation probes on %d test templates", len(sample))
    for idx in sample:
        library = GoldenLibrary(pairs[idx].golden)
        golden = library.get(None)
        warped, corners, warped_corners = _shifted(golden, rng, 2.0, 15.0, 0.02)
        observation: dict[str, Any] = {"test_index": int(idx), "image": pairs[idx].image.name}
        try:
            result = align(warped, golden)
            recovered = cv2.perspectiveTransform(warped_corners, result.homography)
            corner_errors = np.linalg.norm(recovered - corners, axis=2)
            mean_errors.append(float(corner_errors.mean()))
            max_errors.append(float(corner_errors.max()))
            methods[result.method] += 1
            successes_by_method[result.method] += bool(max_errors[-1] <= CORNER_LIMIT_PX)
            observation.update(method=result.method, max_corner_error_px=max_errors[-1])
        except AlignmentError as exc:
            alignment_rejected += 1
            errors[str(exc)] += 1
            observation["error"] = str(exc)
        observations.append(observation)
        clean_warp, _, _ = _shifted(golden, rng, 1.0, 5.0, 0.01)
        contrast = rng.uniform(0.9, 1.1)
        brightness_offset = rng.uniform(-0.1, 0.1) * 255
        noise = rng.normal(0, 3, golden.shape[:2])
        clean = np.clip(
            (clean_warp.astype(np.float32) - 127.5) * contrast
            + 127.5
            + brightness_offset
            + noise[:, :, None],
            0,
            255,
        ).astype(np.uint8)
        outputs = {
            key: _inspect_pair(clean, library, settings, pairs[idx].golden, "orb")
            for key, settings in good_configs.items()
        }
        for key, output in outputs.items():
            if output.ok:
                good_findings[key] += bool(output.defects)
            else:
                good_errors[key][output.error_code] += 1
        selected, unbuffered = outputs["selected"], outputs["no_edge_tolerance"]
        suppressed_false_findings += bool(
            selected.ok and unbuffered.ok and unbuffered.defects and not selected.defects
        )
    count = len(sample)
    success = successes_by_method.total()
    good_results = {
        key: {
            "edge_tolerance_px": settings.edge_tolerance_px,
            "boards_with_false_findings": good_findings[key],
            "system_errors": good_errors[key].total(),
            "system_error_codes": dict(good_errors[key]),
            "false_rejects": good_findings[key] + good_errors[key].total(),
            "false_reject_rate": (good_findings[key] + good_errors[key].total()) / count,
        }
        for key, settings in good_configs.items()
    }
    return (
        {
            "label": "synthetic perturbation",
            "samples": count,
            "rotation_deg": 2.0,
            "shift_px_per_axis": 15.0,
            "scale_delta": 0.02,
            "success_max_corner_error_px": CORNER_LIMIT_PX,
            "successes": success,
            "success_rate": success / count,
            "returned_transforms": len(max_errors),
            "registration_rejections": alignment_rejected,
            "returned_above_corner_limit": len(max_errors) - success,
            "mean_corner_error_px": distribution(mean_errors),
            "max_corner_error_px": distribution(max_errors),
            "methods": dict(methods),
            "successes_by_method": dict(successes_by_method),
            "rejection_reasons": dict(errors),
            "observations": observations,
        },
        {
            "label": "synthetic perturbation of defect-free DeepPCB templates",
            "samples": count,
            "rotation_deg": 1.0,
            "shift_px_per_axis": 5.0,
            "scale_delta": 0.01,
            "contrast_delta": 0.10,
            "brightness_offset_fraction_of_255": 0.10,
            "noise_sigma_gray_levels": 3,
            **good_results["selected"],
            "ablation_no_edge_tolerance": good_results["no_edge_tolerance"],
            "false_finding_boards_cleared_by_tolerance": suppressed_false_findings,
        },
    )


def compare_probes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    """Compare the new policy to baseline geometry on exactly the same synthetic inputs."""
    if before["success_max_corner_error_px"] != after["success_max_corner_error_px"]:
        raise ValueError("Probe corner limits differ")
    limit = after["success_max_corner_error_px"]
    counts = {
        "baseline_bad": 0,
        "baseline_good": 0,
        "baseline_bad_flagged": 0,
        "baseline_bad_corrected": 0,
        "baseline_bad_corrected_by_structural_similarity": 0,
        "baseline_good_falsely_flagged": 0,
        "baseline_good_now_above_limit": 0,
    }
    for old, new in zip(before["observations"], after["observations"], strict=True):
        if (old["test_index"], old["image"]) != (new["test_index"], new["image"]):
            raise ValueError("Probe inputs differ")
        if "error" in old:
            continue
        rejected = "error" in new
        if old["max_corner_error_px"] > limit:
            counts["baseline_bad"] += 1
            counts["baseline_bad_flagged"] += rejected
            corrected = not rejected and new["max_corner_error_px"] <= limit
            counts["baseline_bad_corrected"] += corrected
            counts["baseline_bad_corrected_by_structural_similarity"] += corrected and (
                new["method"] == "similarity"
            )
        else:
            counts["baseline_good"] += 1
            counts["baseline_good_falsely_flagged"] += rejected
            counts["baseline_good_now_above_limit"] += not rejected and new["max_corner_error_px"] > limit
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, help="Use at most N pairs from each split for a quick run.")
    parser.add_argument("--output", type=Path, help="Override the JSON report path.")
    parser.add_argument("--locked-from", type=Path, help="Use previously tuned detection parameters.")
    parser.add_argument("--compare-to", type=Path, help="Pair probe outcomes with a previous report.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    cv2.ocl.setUseOpenCL(False)
    started_at = datetime.now(UTC).isoformat()
    start = perf_counter()
    trainval = read_split(args.dataset, "trainval", args.limit)
    if args.locked_from:
        locked = json.loads(args.locked_from.read_text(encoding="utf-8"))
        config, minimum = Parameters(**locked["params"]), locked["minimum_box_px"]
        tuning = {"locked_from": str(args.locked_from)}
    else:
        config, minimum, tuning = tune(trainval)
    test = read_split(args.dataset, "test", args.limit)
    test_results = evaluate(test, config, minimum, args.dataset)
    robustness, good = synthetic_probes(test, config)
    report = {
        "started_at_utc": started_at,
        "wall_seconds": perf_counter() - start,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "logical_cpu_count": os.cpu_count(),
            "opencv_threads": cv2.getNumThreads(),
            "opencv_opencl": cv2.ocl.useOpenCL(),
        },
        "dataset": str(args.dataset.resolve()),
        "split_sizes": {"trainval": len(trainval), "test": len(test)},
        "limit": args.limit,
        "seed": SEED,
        "iou_strictly_above": IOU_THRESHOLD,
        "params": asdict(config),
        "minimum_box_px": minimum,
        "tuning": tuning,
        "test": test_results,
        "alignment_robustness": robustness,
        "synthetic_good_false_rejects": good,
    }
    if args.compare_to:
        before = json.loads(args.compare_to.read_text(encoding="utf-8"))
        for key in ("dataset", "split_sizes", "seed", "params", "minimum_box_px"):
            if before[key] != report[key]:
                raise ValueError(f"Cannot compare reports with different {key}")
        report["alignment_policy_comparison"] = {
            "baseline_report": str(args.compare_to),
            **compare_probes(before["alignment_robustness"], robustness),
        }
    name = "golden_deeppcb" if args.limit is None else "golden_deeppcb_quick"
    output = args.output or ROOT / "evaluation/reports" / f"{name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, indent=2, ensure_ascii=False)
    output.write_text(report_json + "\n", encoding="utf-8")
    print(report_json)
    logger.info("Wrote report to %s", output)


if __name__ == "__main__":
    main()
