"""Evaluate patch-based anomaly models on the official VisA PCB one-class split."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import resource
import shlex
import shutil
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
import torchvision

from scripts.download_visa import CLASSES, DEFAULT_ROOT, SPLIT_CSV, safe_path, verify
from vision.anomaly.artifact import AnomalyModel, load_artifact, save_artifact
from vision.anomaly.backbone import BackboneName, FeatureBackbone, batches, resolve_device
from vision.anomaly.calibration import (
    labeled_thresholds,
    normal_score_calibration,
    normal_threshold,
    normalize,
)
from vision.anomaly.padim import PaDiM
from vision.anomaly.patchcore import DEFAULT_CANDIDATE_LIMIT, DEFAULT_CORESET_RATIO, PatchCore

METHODS: tuple[tuple[str, BackboneName], ...] = (
    ("patchcore", "resnet18"),
    ("padim", "resnet18"),
    ("patchcore", "wide_resnet50_2"),
)
MIN_RECALL = 0.95
CALIBRATION_FRACTION = 0.10
LATENCY_WARMUP = 3
REVIEW_THRESHOLD = 0.40
FAIL_THRESHOLD = 0.60
JPEG_BUDGET = 200_000
MODEL_BUDGET = 600_000_000
ABLATION_SETTINGS = ((8192, 820), (65536, 820), (65536, 8384), (262144, 820), (262144, 8384))


@dataclass(frozen=True)
class Sample:
    image: Path
    mask: Path | None
    anomalous: bool


def prepare_split(args: argparse.Namespace, board: str) -> tuple[list[Sample], list[Sample], list[Sample]]:
    train, test = [], []
    with (args.root / SPLIT_CSV).open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["object"] != board:
                continue
            if row["label"] not in {"normal", "anomaly"} or row["split"] not in {"train", "test"}:
                raise ValueError(f"Invalid VisA split row: {row}")
            anomalous = row["label"] == "anomaly"
            sample = Sample(
                args.root / safe_path(row["image"]),
                args.root / safe_path(row["mask"]) if row["mask"] else None,
                anomalous,
            )
            if (anomalous and (row["split"] == "train" or sample.mask is None)) or (
                sample.mask is not None and not anomalous
            ):
                raise ValueError(f"Invalid training label or mask for {sample.image}")
            (train if row["split"] == "train" else test).append(sample)
    paths = [sample.image for sample in (*train, *test)]
    if len(paths) != len(set(paths)):
        raise ValueError(f"Duplicate or overlapping image paths in the split for {board}")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(train)
    rng.shuffle(test)
    if args.limit is not None:
        train = train[: args.limit]
        test = [sample for sample in test if sample.anomalous][: args.limit] + [
            sample for sample in test if not sample.anomalous
        ][: args.limit]
        rng.shuffle(test)
    n_calibration = max(1, int(np.ceil(len(train) * CALIBRATION_FRACTION)))
    if len(train) - n_calibration < 2 or len({sample.anomalous for sample in test}) != 2:
        raise ValueError(f"Insufficient official train or test samples for {board}")
    return train[n_calibration:], train[:n_calibration], test


def read_image(path: Path, mode: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def read_mask(sample: Sample, shape: tuple[int, int]) -> np.ndarray:
    if sample.mask is None:
        raise ValueError(f"Missing VisA mask for {sample.image}")
    mask = read_image(sample.mask, cv2.IMREAD_GRAYSCALE)
    if mask.shape != shape or not mask.any():
        raise ValueError(f"Invalid VisA mask: {sample.mask} has shape {mask.shape}, expected {shape}")
    return mask


def image_batches(
    samples: Sequence[Sample], size: int
) -> Iterable[tuple[tuple[Sample, ...], list[np.ndarray]]]:
    for batch in batches(samples, size):
        yield batch, [read_image(sample.image) for sample in batch]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    if scores.ndim != 1 or scores.shape != labels.shape or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("AUROC requires matching one-dimensional labels and finite scores")
    order = np.argsort(scores, kind="stable")
    ranked = scores[order]
    starts = np.r_[0, np.flatnonzero(ranked[:-1] != ranked[1:]) + 1]
    positives = np.add.reduceat(labels[order].astype(np.int64), starts)
    negatives = np.diff(np.r_[starts, len(ranked)]) - positives
    pairs = int(positives.sum()) * int(negatives.sum())
    if not pairs:
        raise ValueError("AUROC requires both classes")
    return float(np.dot(positives, np.cumsum(negatives) - 0.5 * negatives) / pairs)


def operating_point(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    flagged = scores >= threshold
    tp, fp = int((flagged & labels).sum()), int((flagged & ~labels).sum())
    fn, tn = int((~flagged & labels).sum()), int((~flagged & ~labels).sum())
    recall = tp / (tp + fn)
    return {
        "threshold": threshold,
        "recall": recall,
        "missed_defect_rate": 1 - recall,
        "false_reject_rate": fp / (fp + tn),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def test_scores(
    model: AnomalyModel, test: list[Sample], args: argparse.Namespace
) -> tuple[np.ndarray, float, dict[str, int]]:
    rng = np.random.default_rng(args.seed)
    scores, pixels, masks = [], [], []
    for batch, images in image_batches(test, args.batch_size):
        for row, (score, anomaly_map) in zip(batch, model.predict_batch(images), strict=True):
            indices = rng.choice(
                anomaly_map.size, min(args.pixels_per_image, anomaly_map.size), replace=False
            )
            scores.append(score)
            pixels.append(anomaly_map.ravel()[indices])
            if row.mask is None:
                masks.append(np.zeros(len(indices), dtype=bool))
            else:
                masks.append(read_mask(row, anomaly_map.shape).ravel()[indices] > 0)
    truth = np.concatenate(masks)
    return (
        np.asarray(scores),
        auroc(np.concatenate(pixels), truth),
        {"sampled": int(truth.size), "positive": int(truth.sum())},
    )


def latency(model: AnomalyModel, samples: list[Sample], device: torch.device) -> dict[str, float | int]:
    warm = read_image(samples[0].image)
    for _ in range(LATENCY_WARMUP):
        model.predict(warm)
    del warm
    timings = []
    for sample in samples:
        image = read_image(sample.image)
        synchronize(device)
        started = perf_counter()
        model.predict(image)
        synchronize(device)
        timings.append((perf_counter() - started) * 1000)
    return {
        "sample_count": len(timings),
        "mean_ms": float(np.mean(timings)),
        **{f"p{p}_ms": float(np.percentile(timings, p)) for p in (50, 95, 99)},
    }


def select_examples(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, int]:
    groups = {
        "tn": np.flatnonzero(~labels & (scores < threshold)),
        "tp": np.flatnonzero(labels & (scores >= threshold)),
        "fn": np.flatnonzero(labels & (scores < threshold)),
        "fp": np.flatnonzero(~labels & (scores >= threshold)),
    }
    examples = {}
    for category, candidates in groups.items():
        ranked = candidates[np.argsort(scores[candidates], kind="stable")]
        if len(ranked):
            position = {"tn": len(ranked) // 2, "tp": -1, "fp": -1, "fn": 0}[category]
            examples[category] = int(ranked[position])
    return examples


def evaluate(
    args: argparse.Namespace,
    board: str,
    method: str,
    backbone_name: BackboneName,
    split: tuple[list[Sample], list[Sample], list[Sample]],
    path: Path,
    device: torch.device,
    *,
    patchcore_settings: tuple[int, float] | None = None,
) -> dict[str, Any]:
    fit, calibration, test = split
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    backbone = FeatureBackbone(backbone_name, device=device, amp=args.amp)
    settings = {"image_size": args.image_size, "batch_size": args.batch_size, "seed": args.seed}
    candidate_limit, coreset_ratio = patchcore_settings or (args.candidate_limit, args.coreset_ratio)
    model: AnomalyModel = (
        PatchCore(backbone, candidate_limit=candidate_limit, coreset_ratio=coreset_ratio, **settings)
        if method == "patchcore"
        else PaDiM(backbone, **settings)
    )
    started = perf_counter()
    model.fit(read_image(row.image) for row in fit)
    synchronize(device)
    fit_seconds = perf_counter() - started
    normal_scores = [
        score
        for _, images in image_batches(calibration, args.batch_size)
        for score, _ in model.predict_batch(images)
    ]
    threshold = normal_threshold(normal_scores, args.percentile)
    operating_calibration = normal_score_calibration(normal_scores)
    scores, pixel_auroc, pixel_counts = test_scores(model, test, args)
    labels = np.asarray([row.anomalous for row in test])
    labeled = labeled_thresholds(scores, labels, MIN_RECALL)
    examples = select_examples(scores, labels, threshold)
    train_info = {
        "dataset": "VisA",
        "class": board,
        "split": SPLIT_CSV,
        "fit_normal": len(fit),
        "calibration_normal": len(calibration),
        "limit": args.limit,
        "seed": args.seed,
    }
    normalization = {"percentile": 90.0, "mean_raw": float(np.mean(normal_scores))}
    if isinstance(model, PatchCore):
        train_info["fit_patches"] = len(fit) * math.ceil(args.image_size / 8) ** 2
        train_info["candidate_patches"] = min(model.candidate_limit, train_info["fit_patches"])
    save_artifact(
        path,
        model,
        threshold=operating_calibration.review_raw,
        normalization_stats=normalization,
        train_info=train_info,
        calibration=operating_calibration,
    )
    benchmark_samples = test[: args.latency_samples]
    gpu_latency = latency(model, benchmark_samples, device) if device.type == "cuda" else None
    peak_vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.to("cpu")
    cpu_latency = latency(model, benchmark_samples, torch.device("cpu"))
    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics = {
        "class": board,
        "method": method,
        "backbone": backbone_name,
        "weights": backbone.weights_name,
        "method_settings": (
            {"k": model.k, "coreset_ratio": model.coreset_ratio, "candidate_limit": model.candidate_limit}
            if isinstance(model, PatchCore)
            else {"d": model.d, "epsilon": model.epsilon}
        ),
        "train": train_info,
        "test_normal": int((~labels).sum()),
        "test_anomaly": int(labels.sum()),
        "image_auroc": auroc(scores, labels),
        "test_image_score_quantiles": {
            name: {"p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
            for name, values in (("normal", scores[~labels]), ("anomaly", scores[labels]))
        },
        "pixel_auroc": pixel_auroc,
        "pixel_counts": pixel_counts,
        "f1_max_selected_on_test": {"f1": labeled.f1_max, "threshold": labeled.f1_threshold},
        "normal_calibration": operating_point(scores, labels, threshold),
        "recall_95_selected_on_test": operating_point(scores, labels, labeled.recall_threshold),
        "recipe_image_review_or_fail": operating_point(scores, labels, REVIEW_THRESHOLD * 2 * threshold),
        "recipe_image_fail": operating_point(scores, labels, FAIL_THRESHOLD * 2 * threshold),
        "fit_seconds": fit_seconds,
        "vram_peak_bytes": peak_vram,
        "process_rss_high_water_bytes": rss_peak * (1 if sys.platform == "darwin" else 1024),
        "artifact_size_bytes": path.stat().st_size,
        "coreset_patches": len(model.memory_bank) if isinstance(model, PatchCore) else None,
        "latency_batch_1": {"cuda": gpu_latency, "cpu": cpu_latency},
        "examples": {
            key: {
                "image": str(test[i].image.relative_to(args.root)),
                "mask": str(test[i].mask.relative_to(args.root)) if test[i].mask is not None else None,
                "score": float(scores[i]),
            }
            for key, i in examples.items()
        },
    }
    return metrics


def render_examples(
    args: argparse.Namespace, row: dict[str, Any], model_path: Path, device: torch.device
) -> None:
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    model, _, _ = load_artifact(model_path, device)
    threshold = row["normal_calibration"]["threshold"]
    for category, example in row["examples"].items():
        image_path = args.root / example["image"]
        image = read_image(image_path)
        _, anomaly_map = model.predict(image)
        scale = min(1.0, 800 / max(image.shape[:2]))
        size = tuple(round(axis * scale) for axis in image.shape[1::-1])
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        heat = cv2.resize(normalize(anomaly_map, threshold), size, interpolation=cv2.INTER_AREA)
        colors = cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_TURBO)
        overlay = cv2.addWeighted(image, 0.55, colors, 0.45, 0)
        if example["mask"] is not None:
            mask_path = args.root / example["mask"]
            mask = cv2.resize(
                read_image(mask_path, cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_NEAREST
            )
            contours, _ = cv2.findContours(
                (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)
        filename = f"anomaly_{row['class']}_{row['method']}_{row['backbone']}_{category}.jpg"
        destination = args.assets_dir / filename
        for quality in (85, 65, 45, 25):
            ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and len(encoded) < JPEG_BUDGET:
                encoded.tofile(destination)
                example["overlay"] = str(destination)
                break
        else:
            raise RuntimeError(f"Could not encode an overlay below {JPEG_BUDGET} bytes: {destination}")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--limit", type=int, help="Cap train normals and each test label before splitting")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="Use FP16 backbone inference on CUDA")
    parser.add_argument("--skip-wrn", action="store_true")
    parser.add_argument(
        "--patchcore-ablation",
        action="store_true",
        help="Compare candidate and bank sizes without publishing models",
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT)
    parser.add_argument("--coreset-ratio", type=float, default=DEFAULT_CORESET_RATIO)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--pixels-per-image", type=int, default=8192)
    parser.add_argument("--latency-samples", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 3:
        parser.error("--limit must be at least 3")
    if min(args.batch_size, args.pixels_per_image, args.latency_samples, args.threads) < 1:
        parser.error("Batch size, sample counts, and thread counts must be positive")
    if len(args.classes) != len(set(args.classes)):
        parser.error("--classes must not repeat a class")
    if args.candidate_limit < 1 or not 0 < args.coreset_ratio <= 1:
        parser.error("Candidate limit and coreset ratio must be positive and ratio must be at most 1")
    suffix = "_ablation" if args.patchcore_ablation else ""
    suffix += "_quick" if args.limit is not None else ""
    suffix += "_" + "_".join(args.classes) if set(args.classes) != set(CLASSES) else ""
    args.report = args.report or Path(f"evaluation/reports/anomaly_visa{suffix}.json")
    args.models_dir = args.models_dir or Path("models")
    args.assets_dir = args.assets_dir or Path("docs/reports/assets") / (
        f"anomaly{suffix}" if args.limit else ""
    )
    return args


def ablate(args: argparse.Namespace, report: dict[str, Any], device: torch.device) -> None:
    backbones: tuple[BackboneName, ...] = ("resnet18",) if args.skip_wrn else ("resnet18", "wide_resnet50_2")
    report["ablation_settings"] = [
        {"candidate_limit": cap, "target_bank_patches": bank} for cap, bank in ABLATION_SETTINGS
    ]
    with tempfile.TemporaryDirectory(dir=args.models_dir, prefix=".visa-ablation-") as temporary:
        path = Path(temporary) / "candidate.pt"
        for board in args.classes:
            split = prepare_split(args, board)
            for backbone in backbones:
                fit_patches = len(split[0]) * math.ceil(args.image_size / 8) ** 2
                for cap, bank in ABLATION_SETTINGS:
                    candidates = min(fit_patches, cap)
                    ratio = 0.1 if (cap, bank) == ABLATION_SETTINGS[0] else min(bank / candidates, 1.0)
                    print(f"{board} patchcore/{backbone} cap={cap} target={bank}: fitting", flush=True)
                    try:
                        row = evaluate(
                            args,
                            board,
                            "patchcore",
                            backbone,
                            split,
                            path,
                            device,
                            patchcore_settings=(cap, ratio),
                        )
                    finally:
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    report["results"].append(row)
                    path.unlink()
                    print(
                        f"bank={row['coreset_patches']} image AUROC={row['image_auroc']:.4f} "
                        f"pixel AUROC={row['pixel_auroc']:.4f} F1-max={row['f1_max_selected_on_test']['f1']:.4f}",
                        flush=True,
                    )
                    args.report.write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )


def main() -> None:
    args = arguments()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    complete, counts = verify(args.root)
    if not complete:
        available = {
            board
            for board, expected, found, masks, found_masks in counts
            if expected and expected == found and masks == found_masks
        }
        if not set(args.classes) <= available:
            raise RuntimeError(f"Incomplete VisA split in {args.root}; run scripts/download_visa.py")
    device = resolve_device(args.device)
    cuda = device.type == "cuda"
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "command": shlex.join([sys.executable, "-m", "evaluation.anomaly_eval_visa", *sys.argv[1:]]),
        "status": "running",
        "config": {
            **{key: str(x) if isinstance(x, Path) else x for key, x in vars(args).items()},
            "calibration_fraction": CALIBRATION_FRACTION,
            "recall_target_selected_on_test": MIN_RECALL,
            "recipe_anomaly_review_threshold": REVIEW_THRESHOLD,
            "recipe_anomaly_fail_threshold": FAIL_THRESHOLD,
            "latency_warmup_iterations": LATENCY_WARMUP,
        },
        "dataset": {board: {"images": actual, "masks": masks} for board, _, actual, _, masks in counts},
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if cuda else None,
            "cuda": torch.version.cuda,
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
        },
        "results": [],
        "selected_artifacts": {},
        "skipped": [],
    }
    started = perf_counter()
    if args.patchcore_ablation:
        ablate(args, report, device)
    else:
        evaluate_all(args, report, device)
    report["status"] = "completed"
    report["elapsed_seconds"] = perf_counter() - started
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {args.report} ({report['elapsed_seconds']:.1f} s)", flush=True)


def evaluate_all(args: argparse.Namespace, report: dict[str, Any], device: torch.device) -> None:
    cuda = device.type == "cuda"
    for board in args.classes:
        split = prepare_split(args, board)
        candidates = []
        with tempfile.TemporaryDirectory(dir=args.models_dir, prefix=f".{board}-") as temporary:
            for method, backbone in METHODS:
                if backbone == "wide_resnet50_2" and (args.skip_wrn or not cuda):
                    reason = "disabled by --skip-wrn" if args.skip_wrn else "CUDA benchmark unavailable"
                    report["skipped"].append(
                        {"class": board, "method": method, "backbone": backbone, "reason": reason}
                    )
                    print(f"{board} {method}/{backbone}: skipped ({reason})", flush=True)
                    continue
                path = Path(temporary) / f"{method}_{backbone}.pt"
                print(f"{board} {method}/{backbone}: fitting and evaluating", flush=True)
                try:
                    row = evaluate(args, board, method, backbone, split, path, device)
                except torch.cuda.OutOfMemoryError:
                    if backbone != "wide_resnet50_2":
                        raise
                    report["skipped"].append(
                        {
                            "class": board,
                            "method": method,
                            "backbone": backbone,
                            "reason": "CUDA out of memory",
                        }
                    )
                    print(f"{board} {method}/{backbone}: skipped (CUDA out of memory)", flush=True)
                    continue
                finally:
                    if cuda:
                        torch.cuda.empty_cache()
                report["results"].append(row)
                candidates.append((row, path))
                calibration = row["normal_calibration"]
                print(
                    f"{board} {method}/{backbone} image AUROC={row['image_auroc']:.4f}, "
                    f"pixel AUROC={row['pixel_auroc']:.4f}, F1-max={row['f1_max_selected_on_test']['f1']:.4f}, "
                    f"recall={calibration['recall']:.4f}, FRR={calibration['false_reject_rate']:.4f}",
                    flush=True,
                )
            winner, source = max(
                candidates, key=lambda item: (item[0]["image_auroc"], item[0]["pixel_auroc"])
            )
            model_name = (
                f"{winner['method']}_visa_{board}"
                if args.limit is None
                else f"anomaly_quick_{winner['method']}_{board}"
            )
            destination = args.models_dir / f"{model_name}.pt"
            selected_bytes = sum(item["size_bytes"] for item in report["selected_artifacts"].values())
            selected_bytes += source.stat().st_size
            if selected_bytes >= MODEL_BUDGET:
                raise RuntimeError("Selected VisA anomaly artifacts exceed the 600 MB disk budget")
            render_examples(args, winner, source, device)
            if cuda:
                torch.cuda.empty_cache()
            shutil.move(source, destination)
            report["selected_artifacts"][board] = {
                "path": str(destination),
                "method": winner["method"],
                "backbone": winner["backbone"],
                "size_bytes": destination.stat().st_size,
                "selection": "highest test image AUROC, then highest test pixel AUROC",
            }
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
