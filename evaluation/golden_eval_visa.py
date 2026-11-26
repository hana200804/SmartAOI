"""Evaluate classical registered-median golden inspection on the VisA PCB one-class split."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from core.errors import AlignmentError
from evaluation.common_metrics import distribution
from scripts.download_visa import CLASSES, DEFAULT_ROOT, SPLIT_CSV, safe_path
from vision.alignment.registration import AlignmentResult, align
from vision.golden.ssim import ssim
from vision.preprocessing.filters import gaussian_denoise, to_gray
from vision.preprocessing.image_io import load_image

logger = logging.getLogger(__name__)
SEED = 42
IMAGE_SIZE = 512
GOLDEN_COUNT = 15
CALIBRATION_FRACTION = 0.10
MAX_FRR = 0.05
CALIBRATION_FOLDS = 5
PIXELS_PER_IMAGE = 8192
EDGE_RADIUS = 1
BLOB_THRESHOLD = 25
ROI_MIN_COVERAGE = 0.90
FAILURE_SCORE = 2.0
VARIANTS = ("mean_tolerance_diff", "max_blob_fraction", "mean_ssim_drop")


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path | None
    anomalous: bool


def read_split(root: Path, board: str, limit: int | None) -> tuple[list[Sample], list[Sample], list[Sample]]:
    train, test = [], []
    with (root / SPLIT_CSV).open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["object"] != board:
                continue
            label, split = row["label"], row["split"]
            if label not in {"normal", "anomaly"} or split not in {"train", "test"}:
                raise ValueError(f"Invalid VisA CSV row: {row}")
            anomalous = label == "anomaly"
            mask = root / safe_path(row["mask"]) if row["mask"] else None
            if bool(mask) != anomalous or (split == "train" and anomalous):
                raise ValueError(f"Invalid train label or mask: {row}")
            sample = Sample(root / safe_path(row["image"]), mask, anomalous)
            (train if split == "train" else test).append(sample)
    paths = [sample.image for sample in (*train, *test)]
    if len(set(paths)) != len(paths) or not all(path.is_file() for path in paths):
        raise ValueError(f"Missing or overlapping image paths in {board} CSV")
    rng = np.random.default_rng(SEED)
    rng.shuffle(train)
    rng.shuffle(test)
    if limit is not None:
        train = train[:limit]
        test = [sample for sample in test if sample.anomalous][:limit] + [
            sample for sample in test if not sample.anomalous
        ][:limit]
    n_cal = int(np.ceil(len(train) * CALIBRATION_FRACTION))
    if n_cal < 2 or len(train) - n_cal < 3 or len({sample.anomalous for sample in test}) != 2:
        raise ValueError(f"Insufficient normal calibration or test samples for {board}")
    return train[n_cal:], train[:n_cal], test


def register(image: np.ndarray, reference: np.ndarray) -> tuple[AlignmentResult, bool, np.ndarray]:
    """Resolve possible 180-degree capture orientation, then align the board."""
    height, width = reference.shape[:2]
    # Smooth the textured background for registration and retain raw color for scoring.
    registration_image = cv2.GaussianBlur(image, (7, 7), 1.4)
    registration_ref = cv2.GaussianBlur(reference, (7, 7), 1.4)
    small = cv2.resize(to_gray(registration_image), (96, 72), interpolation=cv2.INTER_AREA)
    patch = cv2.resize(to_gray(registration_ref), (96, 72), interpolation=cv2.INTER_AREA)[18:54, 24:72]
    flipped = cv2.rotate(small, cv2.ROTATE_180)
    coarse = [
        float(cv2.matchTemplate(frame, patch, cv2.TM_CCOEFF_NORMED).max()) for frame in (small, flipped)
    ]
    errors = []
    for rotated in sorted((False, True), key=lambda idx: -coarse[idx]):
        oriented = cv2.rotate(registration_image, cv2.ROTATE_180) if rotated else registration_image
        try:
            outcome = align(oriented, registration_ref)
        except AlignmentError as exc:
            errors.append(str(exc))
            continue
        coverage = cv2.warpPerspective(
            np.full((height, width), 255, np.uint8), outcome.homography, (width, height)
        )
        return outcome, rotated, coverage == 255
    raise AlignmentError("Both orientations rejected: " + " | ".join(errors))


def board_mask(golden: np.ndarray) -> np.ndarray:
    """Use the blue PCB substrate to locate a rectangular ROI including surrounding leads."""
    hsv = cv2.cvtColor(golden, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (86, 55, 35), (135, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No blue PCB substrate found on the normal reference")
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    height, width = golden.shape[:2]
    if w * h < 0.08 * width * height:
        raise ValueError("Blue PCB substrate occupies too little of the normal reference")
    margin = round(0.25 * min(w, h))
    mask = np.zeros((height, width), bool)
    mask[max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin] = True
    return mask


class VisaGolden:
    """Classical comparison against a fixed registered median at reduced resolution."""

    def __init__(self, reference: np.ndarray, golden: np.ndarray) -> None:
        self.reference = reference
        self.roi = board_mask(golden)
        self.gray = gaussian_denoise(to_gray(golden))
        blurred = gaussian_denoise(golden)
        kernel = np.ones((2 * EDGE_RADIUS + 1, 2 * EDGE_RADIUS + 1), np.uint8)
        self.upper = cv2.dilate(blurred, kernel)
        self.lower = cv2.erode(blurred, kernel)

    def measure(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, bool]:
        height, width = self.reference.shape[:2]
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        outcome, rotated, coverage = register(resized, self.reference)
        valid = cv2.erode(coverage.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
        roi = valid & self.roi
        if roi.sum() < ROI_MIN_COVERAGE * self.roi.sum():
            raise AlignmentError("Insufficient overlap across the PCB scoring ROI")
        blurred = gaussian_denoise(warp_to_reference(resized, outcome, rotated))
        diff = cv2.max(cv2.subtract(blurred, self.upper), cv2.subtract(self.lower, blurred)).max(axis=2)
        diff[~roi] = 0
        _, similarity = ssim(to_gray(blurred), self.gray)
        mask = cv2.morphologyEx(
            (diff >= BLOB_THRESHOLD).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_area = max((cv2.contourArea(contour) for contour in contours), default=0.0)
        scores = np.array([diff[roi].mean() / 255, max_area / roi.sum(), (1 - similarity[roi].mean()) / 2])
        inverse = np.linalg.inv(outcome.homography)
        heat = cv2.warpPerspective(diff.astype(np.float32) / 255, inverse, (width, height))
        footprint = cv2.warpPerspective(
            roi.astype(np.uint8), inverse, (width, height), flags=cv2.INTER_NEAREST
        )
        if rotated:
            heat, footprint = cv2.rotate(heat, cv2.ROTATE_180), cv2.rotate(footprint, cv2.ROTATE_180)
        return scores, heat, footprint.astype(bool), outcome.method, rotated


def warp_to_reference(image: np.ndarray, outcome: AlignmentResult, rotated: bool) -> np.ndarray:
    height, width = outcome.warped.shape[:2]
    if rotated:
        image = cv2.rotate(image, cv2.ROTATE_180)
    return cv2.warpPerspective(image, outcome.homography, (width, height))


def fit_golden(samples: list[Sample], count: int) -> tuple[VisaGolden, dict[str, Any]]:
    started = perf_counter()
    first = load_image(samples[0].image)
    size = tuple(round(IMAGE_SIZE * axis / max(first.shape[:2])) for axis in first.shape[1::-1])
    reference = cv2.resize(first, size, interpolation=cv2.INTER_AREA)
    stack = [reference]
    used = [samples[0].image]
    rejected = Counter()
    methods = Counter()
    rotated = 0
    for sample in samples[1:]:
        image = cv2.resize(load_image(sample.image), size, interpolation=cv2.INTER_AREA)
        try:
            outcome, flipped, valid = register(image, reference)
        except AlignmentError as exc:
            rejected[str(exc)] += 1
            continue
        warped = warp_to_reference(image, outcome, flipped)
        warped[~valid] = reference[~valid]
        stack.append(warped)
        used.append(sample.image)
        methods[outcome.method] += 1
        rotated += flipped
        if len(stack) == count:
            break
    if len(stack) != count:
        raise RuntimeError(f"Only {len(stack)} out of {count} normal references registered")
    model = VisaGolden(reference, np.median(np.stack(stack), axis=0).astype(np.uint8))
    return model, {
        "reference": used[0],
        "used_train_images": used,
        "canonical_size_wh": size,
        "board_roi_fraction": float(model.roi.mean()),
        "registration_methods": dict(methods),
        "rotated_180": rotated,
        "registration_rejections": rejected.total(),
        "registration_rejection_reasons": dict(rejected),
        "fit_seconds": perf_counter() - started,
    }


def normal_threshold(scores: np.ndarray) -> float | None:
    """Lowest observed score boundary allowing the empirical FRR budget, with ties."""
    reject_budget = int(np.floor(MAX_FRR * len(scores)))
    boundary = float(np.sort(scores)[::-1][reject_budget])
    return None if boundary == FAILURE_SCORE else boundary


def choose_variant(scores: np.ndarray) -> tuple[int, list[dict[str, Any]]]:
    """Favor the least cross-validated normal FRR, locking a fresh threshold on all normal rows."""
    results = []
    folds = np.arange(len(scores)) % CALIBRATION_FOLDS
    for index, name in enumerate(VARIANTS):
        column = scores[:, index]
        false_rejects = 0
        for fold in np.unique(folds):
            threshold = normal_threshold(column[folds != fold])
            held = column[folds == fold]
            false_rejects += int((held > (threshold if threshold is not None else 1.0)).sum())
        threshold = normal_threshold(column)
        rejected = int((column > (threshold if threshold is not None else 1.0)).sum())
        results.append(
            {
                "variant": name,
                "threshold": threshold,
                "constraint_feasible": threshold is not None,
                "calibration_frr": rejected / len(column),
                "cross_validated_normal_frr": false_rejects / len(column),
            }
        )
    selected = min(
        range(len(results)),
        key=lambda index: (
            not results[index]["constraint_feasible"],
            results[index]["cross_validated_normal_frr"],
        ),
    )
    return selected, results


def ranking_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float | None]:
    """Calculate AUROC with half credit for ties and the exact F1-max sweep."""
    if not len(scores):
        return {"auroc": None, "f1_max_selected_on_test": None}
    order = np.argsort(scores, kind="stable")
    ranked = scores[order]
    starts = np.r_[0, np.flatnonzero(ranked[:-1] != ranked[1:]) + 1]
    positive = np.add.reduceat(labels[order].astype(np.int64), starts)
    negative = np.diff(np.r_[starts, len(ranked)]) - positive
    pairs = int(positive.sum()) * int(negative.sum())
    if not pairs:
        return {"auroc": None, "f1_max_selected_on_test": None}
    area = np.dot(positive, np.cumsum(negative) - 0.5 * negative) / pairs
    tp, fp = np.cumsum(positive[::-1]), np.cumsum(negative[::-1])
    f1 = 2 * tp / (tp + fp + positive.sum())
    return {"auroc": float(area), "f1_max_selected_on_test": float(f1.max())}


def operating_point(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    flagged = scores > threshold
    tp, fp = int((flagged & labels).sum()), int((flagged & ~labels).sum())
    fn, tn = int((~flagged & labels).sum()), int((~flagged & ~labels).sum())
    return {
        "recall": tp / (tp + fn),
        "false_reject_rate": fp / (fp + tn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def load_mask(sample: Sample, shape: tuple[int, int]) -> np.ndarray | None:
    if sample.mask is None:
        return None
    mask = cv2.imdecode(np.fromfile(sample.mask, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape or not mask.any():
        raise ValueError(f"Missing, invalid or empty mask for {sample.image}: {sample.mask}")
    return mask


def render_example(
    model: VisaGolden, root: Path, sample: Sample, score: float, destination: Path
) -> dict[str, Any]:
    image = load_image(sample.image)
    truth = load_mask(sample, image.shape[:2])
    _, heat, footprint, method, flipped = model.measure(image)
    size = tuple(round(600 * axis / max(image.shape[:2])) for axis in image.shape[1::-1])
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    heat = cv2.resize(heat, size)
    roi = cv2.resize(footprint.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    color = cv2.applyColorMap(np.uint8(np.clip(heat * 4, 0, 1) * 255), cv2.COLORMAP_TURBO)
    alpha = 0.55 * np.clip(heat * 4, 0, 1)[:, :, None]
    canvas = np.uint8(image * (1 - alpha) + color * alpha)
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (211, 175, 38), 1)
    if truth is not None:
        mask = cv2.resize(truth, size, interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(np.uint8(mask > 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 255, 255), 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError(f"Cannot encode example {destination}")
    encoded.tofile(destination)
    return {
        "image": str(sample.image.relative_to(root)),
        "mask": str(sample.mask.relative_to(root)) if sample.mask else None,
        "asset": str(destination),
        "bytes": encoded.size,
        "score": score,
        "method": method,
        "rotated_180": flipped,
    }


def evaluate_board(root: Path, board: str, limit: int | None, assets: Path | None) -> dict[str, Any]:
    fit, calibration, test = read_split(root, board, limit)
    count = GOLDEN_COUNT if limit is None else min(GOLDEN_COUNT, max(3, len(fit) // 2))
    model, fit_info = fit_golden(fit, count)
    fit_info["reference"] = str(fit_info["reference"].relative_to(root))
    fit_info["used_train_images"] = [str(path.relative_to(root)) for path in fit_info["used_train_images"]]
    calibration_scores = np.full((len(calibration), len(VARIANTS)), FAILURE_SCORE)
    calibration_failures = Counter()
    for index, sample in enumerate(calibration):
        try:
            calibration_scores[index] = model.measure(load_image(sample.image))[0]
        except AlignmentError as exc:
            calibration_failures[str(exc)] += 1
    selected, variants = choose_variant(calibration_scores)
    threshold = variants[selected]["threshold"]
    logger.info(
        "%s selected %s using %d calibration normals, %d failed to register",
        board,
        VARIANTS[selected],
        len(calibration),
        calibration_failures.total(),
    )

    rng = np.random.default_rng(SEED)
    labels = np.asarray([sample.anomalous for sample in test])
    scores = np.full((len(test), len(VARIANTS)), FAILURE_SCORE)
    success = np.zeros(len(test), bool)
    timings, successful_timings = [], []
    methods, failures = Counter(), Counter()
    rotated_count = 0
    pixel_values, pixel_labels, pixel_roi = [], [], []
    for index, sample in enumerate(test):
        image = load_image(sample.image)
        started = perf_counter()
        try:
            row_scores, heat, footprint, method, rotated = model.measure(image)
        except AlignmentError as exc:
            timings.append((perf_counter() - started) * 1000)
            failures[str(exc)] += 1
        else:
            timings.append((perf_counter() - started) * 1000)
            successful_timings.append(timings[-1])
            scores[index] = row_scores
            success[index] = True
            methods[method] += 1
            rotated_count += rotated
        # Advance the same per-image sampling sequence even when registration breaks.
        height, width = image.shape[:2]
        indices = rng.choice(height * width, min(PIXELS_PER_IMAGE, height * width), replace=False)
        truth = load_mask(sample, (height, width))
        if success[index]:
            pixel_values.append(cv2.resize(heat, (width, height)).ravel()[indices])
            pixel_labels.append(
                truth.ravel()[indices] > 0 if truth is not None else np.zeros(len(indices), bool)
            )
            pixel_roi.append(
                cv2.resize(
                    footprint.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                ).ravel()[indices]
                > 0
            )

    values = np.concatenate(pixel_values) if pixel_values else np.empty(0, np.float32)
    targets = np.concatenate(pixel_labels) if pixel_labels else np.empty(0, bool)
    region = np.concatenate(pixel_roi) if pixel_roi else np.empty(0, bool)
    selected_scores = scores[:, selected]
    examples = {}
    if assets is not None and board in ("pcb1", "pcb3"):
        for kind, label in (("normal", False), ("defect", True)):
            candidates = np.flatnonzero((labels == label) & success)
            if not len(candidates):
                logger.warning("%s has no registered %s example", board, kind)
                continue
            ranked = candidates[np.argsort(selected_scores[candidates], kind="stable")]
            example_index = ranked[len(ranked) // 2]
            examples[kind] = render_example(
                model,
                root,
                test[example_index],
                float(selected_scores[example_index]),
                assets / f"golden_visa_{board}_{kind}.jpg",
            )
    variants_test = {name: ranking_metrics(scores[:, idx], labels) for idx, name in enumerate(VARIANTS)}
    operating_threshold = threshold if threshold is not None else 1.0
    operating = operating_point(selected_scores, labels, operating_threshold)
    operating["defect_score_recall_excluding_registration_failures"] = float(
        (labels & success & (selected_scores > operating_threshold)).sum() / labels.sum()
    )
    result = {
        "class": board,
        "fit": fit_info,
        "fit_normal_pool": len(fit),
        "calibration_normal_count": len(calibration),
        "calibration_normal_images": [str(row.image.relative_to(root)) for row in calibration],
        "calibration_registration_failures": calibration_failures.total(),
        "calibration_failure_reasons": dict(calibration_failures),
        "calibration_variants": variants,
        "selected_variant": VARIANTS[selected],
        "test_normal": int((~labels).sum()),
        "test_anomaly": int(labels.sum()),
        "test_variants": variants_test,
        "test_image_auroc": variants_test[VARIANTS[selected]]["auroc"],
        "test_f1_max_selected_on_test": variants_test[VARIANTS[selected]]["f1_max_selected_on_test"],
        "test_registered_only": ranking_metrics(selected_scores[success], labels[success]),
        "test_at_normal_calibration_threshold": (
            {"threshold": threshold, **operating} if threshold is not None else None
        ),
        "test_fail_safe_operating_point": {
            "threshold": operating_threshold,
            **operating,
        },
        "test_pixel": {
            "full_image_auroc_registered_only": ranking_metrics(values, targets)["auroc"],
            "roi_auroc_registered_only": ranking_metrics(values[region], targets[region])["auroc"],
            "sampled": len(targets),
            "positives": int(targets.sum()),
            "roi_sampled": int(region.sum()),
            "roi_positives": int(targets[region].sum()),
        },
        "test_registration": {
            "failure_rate": failures.total() / len(test),
            "failed_normal": int((~success & ~labels).sum()),
            "failed_anomaly": int((~success & labels).sum()),
            "failure_reasons": dict(failures),
            "methods": dict(methods),
            "rotated_180": rotated_count,
        },
        "test_latency_ms": distribution(timings),
        "test_registered_only_latency_ms": distribution(successful_timings),
        "examples": examples,
    }
    logger.info(
        "%s image AUROC %.4f, F1-max %.4f, registered %d/%d, fail-safe %s",
        board,
        result["test_image_auroc"],
        result["test_f1_max_selected_on_test"],
        success.sum(),
        len(test),
        result["test_fail_safe_operating_point"]["confusion"],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/reports/assets"))
    parser.add_argument("--limit", type=int, help="Smoke test cap on train normals and each test label.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 11:
        parser.error("--limit must be at least 11")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    cv2.ocl.setUseOpenCL(False)
    started_at = datetime.now(UTC).isoformat()
    start = perf_counter()
    results = [
        evaluate_board(args.root, board, args.limit, args.assets_dir if args.limit is None else None)
        for board in CLASSES
    ]
    report = {
        "command": shlex.join([sys.executable, "-m", "evaluation.golden_eval_visa", *sys.argv[1:]]),
        "started_at_utc": started_at,
        "wall_seconds": perf_counter() - start,
        "dataset": str(args.root),
        "split_csv": SPLIT_CSV,
        "limit": args.limit,
        "config": {
            "seed": SEED,
            "golden_count": GOLDEN_COUNT,
            "work_image_long_side_px": IMAGE_SIZE,
            "edge_radius_work_px": EDGE_RADIUS,
            "blob_threshold": BLOB_THRESHOLD,
            "minimum_roi_coverage": ROI_MIN_COVERAGE,
            "calibration_fraction": CALIBRATION_FRACTION,
            "calibration_folds": CALIBRATION_FOLDS,
            "target_max_calibration_frr": MAX_FRR,
            "max_pixels_sampled_per_image": PIXELS_PER_IMAGE,
            "registration_failure_score": FAILURE_SCORE,
            "calibration_score_rule": "Flag scores strictly above threshold and all registration failures",
            "variant_selection_rule": "Minimize five-fold normal-only validation FRR, ties in declared order",
        },
        "environment": {
            "device": "cpu",
            "opencv_threads": cv2.getNumThreads(),
            "opencv": cv2.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "results": results,
        "macro": {
            key: float(np.mean([r[key] for r in results]))
            for key in ("test_image_auroc", "test_f1_max_selected_on_test")
        },
    }
    filename = "golden_visa_quick.json" if args.limit is not None else "golden_visa.json"
    output = args.report or Path("evaluation/reports") / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    logger.info("CPU evaluation finished in %.1f s. Report: %s", report["wall_seconds"], output)


if __name__ == "__main__":
    main()
