"""Compare VisA anomaly rules using normal calibration and disjoint labeled splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from math import ceil, comb, isfinite
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from core.errors import AlignmentError
from core.models import Verdict
from evaluation.anomaly_eval_visa import CALIBRATION_FRACTION, Sample, auroc, prepare_split, read_image
from evaluation.anomaly_line_operating_point import REPORT as LINE_REPORT
from evaluation.anomaly_line_operating_point import new_confusion, summarize
from evaluation.golden_eval_visa import (
    FAILURE_SCORE,
    GOLDEN_COUNT,
    VARIANTS,
    VisaGolden,
    choose_variant,
    fit_golden,
)
from evaluation.golden_eval_visa import Sample as GoldenSample
from scripts.download_visa import DEFAULT_ROOT, SPLIT_CSV
from vision.anomaly.backbone import BackboneName, FeatureBackbone, resolve_device
from vision.anomaly.calibration import NormalScoreCalibration, normal_score_calibration
from vision.anomaly.patchcore import DEFAULT_CANDIDATE_LIMIT, DEFAULT_CORESET_RATIO, PatchCore

REPORT = Path("evaluation/reports/anomaly_escape_study.json")
ROOT = Path(__file__).resolve().parents[1]
BOARDS = ("pcb1", "pcb2", "pcb3")
BACKBONES: tuple[BackboneName, ...] = ("resnet18", "wide_resnet50_2")
SEED = 42
LABELED_SEED = 2026
LABELED_VALIDATION_FRACTION = 0.40
LARGE_NORMAL_FRACTION = 0.30
IMAGE_SIZE = 256
FIT_BATCH_SIZE = 4
ROI_STARTS = (0, 1, 2)
ROI_DIVISIONS = 4
ROI_WIDTH = 2
GOLDEN_WEIGHT = 0.5
MIN_ESCAPE_REDUCTION = 0.05
MAX_FRR_INCREASE = 0.02
MAX_NORMAL_HOLD_INCREASE = 0.05
FAMILY_ALPHA = 0.05


@dataclass(frozen=True)
class StudySplit:
    fit: list[Sample]
    normal_calibration: list[Sample]
    small_count: int
    validation: list[Sample]
    test: list[Sample]


@dataclass(frozen=True)
class PatchScores:
    whole: float
    rois: tuple[float, ...]


@dataclass(frozen=True)
class Evidence:
    patch: PatchScores
    golden: np.ndarray | None


@dataclass(frozen=True)
class Rule:
    calibration: NormalScoreCalibration
    score: Callable[[Evidence], float | None]

    def verdict(self, row: Evidence) -> Verdict:
        score = self.score(row)
        if score is None or not isfinite(score):
            return Verdict.REVIEW
        if score >= self.calibration.fail_raw:
            return Verdict.FAIL
        if score >= self.calibration.review_raw:
            return Verdict.REVIEW
        return Verdict.PASS


def split_labeled(samples: Sequence[Sample]) -> tuple[list[Sample], list[Sample]]:
    rng = np.random.default_rng(LABELED_SEED)
    validation_indices = set()
    for anomalous in (False, True):
        indices = [i for i, sample in enumerate(samples) if sample.anomalous == anomalous]
        count = ceil(len(indices) * LABELED_VALIDATION_FRACTION)
        if not 0 < count < len(indices):
            raise ValueError("Both labeled partitions need normals and anomalies")
        validation_indices.update(rng.permutation(indices)[:count].tolist())
    return (
        [sample for i, sample in enumerate(samples) if i in validation_indices],
        [sample for i, sample in enumerate(samples) if i not in validation_indices],
    )


def make_split(root: Path, board: str) -> StudySplit:
    old_fit, small, official_test = prepare_split(argparse.Namespace(root=root, seed=SEED, limit=None), board)
    count = ceil((len(old_fit) + len(small)) * LARGE_NORMAL_FRACTION)
    extra = count - len(small)
    validation, test = split_labeled(official_test)
    return StudySplit(old_fit[extra:], small + old_fit[:extra], len(small), validation, test)


def partition_info(samples: list[Sample], root: Path) -> dict[str, Any]:
    names = sorted(sample.image.relative_to(root).as_posix() for sample in samples)
    anomalous = sum(sample.anomalous for sample in samples)
    return {
        "normal": len(samples) - anomalous,
        "anomalous": anomalous,
        "paths_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
    }


def patch_scores(model: PatchCore, image: np.ndarray) -> PatchScores:
    whole, heatmap = model.predict(image)
    height, width = heatmap.shape
    if min(height, width) < ROI_DIVISIONS or not np.isfinite(whole) or not np.isfinite(heatmap).all():
        raise ValueError("Invalid PatchCore score or heatmap")
    rois = tuple(
        float(
            heatmap[
                y * height // ROI_DIVISIONS : (y + ROI_WIDTH) * height // ROI_DIVISIONS,
                x * width // ROI_DIVISIONS : (x + ROI_WIDTH) * width // ROI_DIVISIONS,
            ].max()
        )
        for y in ROI_STARTS
        for x in ROI_STARTS
    )
    return PatchScores(whole, rois)


def fit_patchcore(
    split: StudySplit, device: torch.device
) -> tuple[PatchCore, list[PatchScores], list[PatchScores], dict[str, float]]:
    validation_labels = np.asarray([sample.anomalous for sample in split.validation])
    ranking = {}
    best_rank = -1.0
    for name in BACKBONES:
        print(f"  Fitting {name} and scoring labeled validation", flush=True)
        model = PatchCore(
            FeatureBackbone(name, device=device),
            image_size=IMAGE_SIZE,
            batch_size=FIT_BATCH_SIZE,
            seed=SEED,
        )
        model.fit(read_image(sample.image) for sample in split.fit)
        validation = [patch_scores(model, read_image(sample.image)) for sample in split.validation]
        ranking[name] = rank = auroc(np.asarray([row.whole for row in validation]), validation_labels)
        if rank > best_rank:
            selected, selected_validation, best_rank = model, validation, rank
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    calibration = [patch_scores(selected, read_image(sample.image)) for sample in split.normal_calibration]
    return selected, calibration, selected_validation, ranking


def golden_scores(model: VisaGolden, image: np.ndarray) -> np.ndarray | None:
    try:
        scores = model.measure(image)[0]
    except AlignmentError:
        return None
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite golden-sample score")
    return scores


def attach_golden(
    patches: Sequence[PatchScores], samples: Sequence[Sample], golden: VisaGolden
) -> list[Evidence]:
    return [
        Evidence(patch, golden_scores(golden, read_image(sample.image)))
        for patch, sample in zip(patches, samples, strict=True)
    ]


def whole_score(row: Evidence) -> float:
    return row.patch.whole


def fit_rules(normal: list[Evidence], small_count: int) -> tuple[dict[str, Rule], dict[str, Any]]:
    whole = [row.patch.whole for row in normal]
    baseline = normal_score_calibration(whole[:small_count])
    larger = normal_score_calibration(whole)
    roi_p90 = tuple(
        normal_score_calibration(scores).review_raw
        for scores in zip(*(row.patch.rois for row in normal), strict=True)
    )

    def roi_score(row: Evidence) -> float:
        return max(score / anchor for score, anchor in zip(row.patch.rois, roi_p90, strict=True))

    valid_golden = [row.golden for row in normal if row.golden is not None]
    calibration_matrix = np.stack(
        [row.golden if row.golden is not None else np.full(len(VARIANTS), FAILURE_SCORE) for row in normal]
    )
    golden_index, golden_candidates = choose_variant(calibration_matrix)
    golden_calibration = normal_score_calibration([float(scores[golden_index]) for scores in valid_golden])

    def fusion_score(row: Evidence) -> float | None:
        if row.golden is None:
            return None
        patch = larger.normalize(row.patch.whole)
        golden = golden_calibration.normalize(float(row.golden[golden_index]))
        return (1 - GOLDEN_WEIGHT) * patch + GOLDEN_WEIGHT * golden

    fusion_normal = [score for row in normal if (score := fusion_score(row)) is not None]
    return {
        "baseline": Rule(baseline, whole_score),
        "larger_calibration": Rule(larger, whole_score),
        "roi_ensemble": Rule(normal_score_calibration([roi_score(row) for row in normal]), roi_score),
        "golden_fusion": Rule(normal_score_calibration(fusion_normal), fusion_score),
    }, {
        "roi_p90": roi_p90,
        "golden_selected_score": VARIANTS[golden_index],
        "golden_score_candidates": golden_candidates,
        "golden_normal_calibration": asdict(golden_calibration),
        "golden_calibration_alignment_errors": len(normal) - len(valid_golden),
    }


def measure(rules: dict[str, Rule], rows: list[Evidence], samples: list[Sample]) -> dict[str, dict[str, Any]]:
    labels = [sample.anomalous for sample in samples]
    reference = [rules["baseline"].verdict(row) for row in rows]
    measurements = {}
    for name, rule in rules.items():
        confusion = new_confusion()
        fixed = regressed = alignment_errors = 0
        for row, anomalous, baseline in zip(rows, labels, reference, strict=True):
            verdict = rule.verdict(row)
            confusion["defective" if anomalous else "good"][verdict.value] += 1
            alignment_errors += int(name == "golden_fusion" and row.golden is None)
            if anomalous:
                fixed += int(baseline == Verdict.PASS and verdict != Verdict.PASS)
                regressed += int(baseline != Verdict.PASS and verdict == Verdict.PASS)
        discordant = fixed + regressed
        good = confusion["good"]
        measurements[name] = {
            **summarize(confusion),
            "normal_hold_rate": (good["REVIEW"] + good["FAIL"]) / sum(good.values()),
            "golden_alignment_errors": alignment_errors,
            "defective_escapes_prevented_vs_baseline": fixed,
            "defective_escapes_added_vs_baseline": regressed,
            "paired_escape_one_sided_p": sum(comb(discordant, i) for i in range(fixed, discordant + 1))
            / 2**discordant,
        }
    return measurements


def meets_tradeoff(result: dict[str, Any], baseline: dict[str, Any]) -> bool:
    tolerance = 1e-12
    return (
        baseline["escape_rate"] - result["escape_rate"] >= MIN_ESCAPE_REDUCTION - tolerance
        and result["false_reject_rate"] - baseline["false_reject_rate"] <= MAX_FRR_INCREASE + tolerance
        and result["normal_hold_rate"] - baseline["normal_hold_rate"] <= MAX_NORMAL_HOLD_INCREASE + tolerance
    )


def nominate(validation: dict[str, dict[str, Any]]) -> str | None:
    eligible = [
        name
        for name, result in validation.items()
        if name != "baseline" and meets_tradeoff(result, validation["baseline"])
    ]
    return min(
        eligible,
        key=lambda name: (
            validation[name]["escape_rate"],
            validation[name]["normal_hold_rate"],
            validation[name]["false_reject_rate"],
        ),
        default=None,
    )


def evaluate_board(root: Path, board: str, device: torch.device) -> dict[str, Any]:
    split = make_split(root, board)
    print(f"{board}: fit={len(split.fit)}, calibration={split.small_count}/{len(split.normal_calibration)}")
    model, calibration_patches, validation_patches, ranking = fit_patchcore(split, device)
    print("  Fitting golden sample and calibrating all rules", flush=True)
    cv2.setRNGSeed(SEED)
    golden, fit_info = fit_golden(
        [GoldenSample(row.image, row.mask, row.anomalous) for row in split.fit], GOLDEN_COUNT
    )
    rules, rule_inputs = fit_rules(
        attach_golden(calibration_patches, split.normal_calibration, golden), split.small_count
    )
    validation = measure(rules, attach_golden(validation_patches, split.validation, golden), split.validation)
    selected = nominate(validation)
    print(f"  Rules locked, validation nominee={selected}; scoring held-out test", flush=True)
    test_rows = []
    for sample in split.test:
        image = read_image(sample.image)
        test_rows.append(Evidence(patch_scores(model, image), golden_scores(golden, image)))
    test = measure(rules, test_rows, split.test)
    passes = (
        selected is not None
        and meets_tradeoff(test[selected], test["baseline"])
        and test[selected]["paired_escape_one_sided_p"] <= FAMILY_ALPHA / len(BOARDS)
    )
    return {
        "split": {
            name: partition_info(samples, root)
            for name, samples in (
                ("fit", split.fit),
                ("small_normal_calibration", split.normal_calibration[: split.small_count]),
                ("large_normal_calibration", split.normal_calibration),
                ("labeled_validation", split.validation),
                ("held_out_test", split.test),
            )
        },
        "backbone": model.backbone.name,
        "backbone_validation_auroc": ranking,
        "golden_fit_images": [path.relative_to(root).as_posix() for path in fit_info["used_train_images"]],
        "validation_nominee": selected,
        "confirmed_variant": selected if passes else None,
        "methods": {
            name: {
                "calibration": {**asdict(rule.calibration), "fail_raw": rule.calibration.fail_raw},
                "validation": validation[name],
                "test": test[name],
            }
            for name, rule in rules.items()
        },
        **rule_inputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic = True
    device = resolve_device(args.device)
    historical = json.loads(LINE_REPORT.read_text(encoding="utf-8"))["classes"]
    golden_sources = [
        ROOT / "evaluation/golden_eval_visa.py",
        *sorted((ROOT / "vision/alignment").glob("*.py")),
    ]
    report = {
        "command": shlex.join([sys.executable, "-m", "evaluation.anomaly_escape_study", *sys.argv[1:]]),
        "dataset": f"VisA official {SPLIT_CSV}",
        "historical_line_report": str(LINE_REPORT.relative_to(ROOT)),
        "historical_line_operating_point": {
            board: {key: data[key] for key in ("escape_rate", "false_reject_rate")}
            for board, data in historical.items()
        },
        "config": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__),
            "opencv": cv2.__version__,
            "fit_seed": SEED,
            "labeled_seed": LABELED_SEED,
            "labeled_validation_fraction": LABELED_VALIDATION_FRACTION,
            "small_normal_calibration_fraction": CALIBRATION_FRACTION,
            "large_normal_calibration_fraction": LARGE_NORMAL_FRACTION,
            "fit_batch_size": FIT_BATCH_SIZE,
            "image_size": IMAGE_SIZE,
            "candidate_limit": DEFAULT_CANDIDATE_LIMIT,
            "coreset_ratio": DEFAULT_CORESET_RATIO,
            "backbone_candidates": BACKBONES,
            "backbone_selection": "maximum whole-image PatchCore AUROC on labeled validation",
            "threshold_selection": "normal calibration only: REVIEW at p90, FAIL at p99 + 0.5 * robust scale",
            "roi_starts": ROI_STARTS,
            "roi_divisions_per_axis": ROI_DIVISIONS,
            "roi_width_in_divisions": ROI_WIDTH,
            "golden_reference_count": GOLDEN_COUNT,
            "golden_fusion_weight": GOLDEN_WEIGHT,
            "golden_alignment_error_verdict": Verdict.REVIEW.value,
            "min_escape_reduction": MIN_ESCAPE_REDUCTION,
            "max_false_reject_increase": MAX_FRR_INCREASE,
            "max_normal_hold_increase": MAX_NORMAL_HOLD_INCREASE,
            "paired_escape_bonferroni_alpha": FAMILY_ALPHA / len(BOARDS),
            "verdict_scope": "offline image-score rules; normal hold includes both REVIEW and FAIL",
            "held_out_scope": "disjoint within this study; prior work reported on the full official test",
        },
        "split_csv_sha256": hashlib.sha256((args.root / SPLIT_CSV).read_bytes()).hexdigest(),
        "golden_source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in golden_sources
        },
        "classes": {},
    }
    for board in BOARDS:
        result = evaluate_board(args.root, board, device)
        report["classes"][board] = result
        for name, method in result["methods"].items():
            test = method["test"]
            print(
                f"{board} {name}: escape={test['escape_rate']:.2%} "
                f"FRR={test['false_reject_rate']:.2%} hold={test['normal_hold_rate']:.2%}",
                flush=True,
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
