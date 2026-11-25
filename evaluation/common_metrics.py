"""Bounding-box and latency metrics shared by offline evaluations."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.models import BBox


def box_iou(first: BBox, second: BBox) -> float:
    ax1, ay1, ax2, ay2 = first.xyxy
    bx1, by1, bx2, by2 = second.xyxy
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = first.area + second.area - intersection
    return intersection / union if union else 0.0


def match_boxes(
    predicted: Sequence[BBox], expected: Sequence[BBox], threshold: float = 0.33
) -> list[tuple[int, int]]:
    """Match each box at most once, in descending order of IoU above the threshold."""
    edges = []
    for pred_idx, prediction in enumerate(predicted):
        for gt_idx, truth in enumerate(expected):
            iou = box_iou(prediction, truth)
            if iou > threshold:
                edges.append((iou, pred_idx, gt_idx))
    used_pred, used_gt = set(), set()
    matches = []
    for _, pred_idx, gt_idx in sorted(edges, key=lambda edge: -edge[0]):
        if pred_idx not in used_pred and gt_idx not in used_gt:
            matches.append((pred_idx, gt_idx))
            used_pred.add(pred_idx)
            used_gt.add(gt_idx)
    return matches


@dataclass
class DetectionCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, predicted: int, expected: int, matched: int) -> None:
        self.tp += matched
        self.fp += predicted - matched
        self.fn += expected - matched

    def metrics(self) -> dict[str, int | float]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": p, "recall": r, "f1": self.f1}

    @property
    def f1(self) -> float:
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0


def distribution(values: Sequence[float]) -> dict[str, float | None]:
    if not len(values):
        return dict.fromkeys(("mean", "p50", "p95", "p99", "max"))
    p50, p95, p99 = np.percentile(values, (50, 95, 99)).tolist()
    return {"mean": float(np.mean(values)), "p50": p50, "p95": p95, "p99": p99, "max": max(values)}
