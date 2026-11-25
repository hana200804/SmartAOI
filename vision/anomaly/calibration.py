"""Select image thresholds and map the calibrated raw threshold to 0.5."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class LabeledThresholds:
    f1_threshold: float
    f1_max: float
    recall_threshold: float


@dataclass(frozen=True)
class NormalScoreCalibration:
    """A sigmoid centered on the held-out normal p90, scaled by robust spread."""

    median: float
    mad: float
    scale: float
    review_raw: float
    p99: float
    count: int

    def __post_init__(self) -> None:
        values = (self.median, self.mad, self.scale, self.review_raw, self.p99, self.fail_raw)
        if (
            not all(isfinite(value) for value in values)
            or not 0 <= self.median <= self.review_raw <= self.p99 < self.fail_raw
            or self.mad < 0
            or min(self.scale, self.review_raw, self.count) <= 0
        ):
            raise ValueError("Invalid normal-score calibration statistics")

    @property
    def fail_raw(self) -> float:
        return self.p99 + 0.5 * self.scale

    @overload
    def normalize(self, score: float) -> float: ...

    @overload
    def normalize(self, score: NDArray[np.float32]) -> NDArray[np.float32]: ...

    def normalize(self, score: float | NDArray[np.float32]) -> float | NDArray[np.float32]:
        z = (score - self.review_raw) / self.scale
        if isinstance(z, np.ndarray):
            return 1.0 / (1.0 + np.exp(-np.clip(z, -80.0, 80.0)))
        return 1.0 / (1.0 + exp(-max(-80.0, min(z, 80.0))))


def _normal_scores(scores: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Normal calibration requires finite, nonnegative scores")
    return values


def normal_score_calibration(scores: ArrayLike) -> NormalScoreCalibration:
    values = _normal_scores(scores)
    q25, median, q75, p90, p99 = (float(value) for value in np.percentile(values, [25, 50, 75, 90, 99]))
    mad = float(np.median(np.abs(values - median)))
    floor = float(np.finfo(np.float32).eps) * max(1.0, p99)
    scale = 1.4826 * mad
    if scale < floor:
        scale = max((q75 - q25) / 1.349, floor)
    return NormalScoreCalibration(median, mad, scale, max(p90, floor), max(p99, floor), len(values))


def normal_threshold(scores: ArrayLike, percentile: float = 95.0) -> float:
    values = _normal_scores(scores)
    return max(float(np.percentile(values, percentile)), float(np.finfo(np.float32).eps))


def labeled_thresholds(scores: ArrayLike, labels: ArrayLike, min_recall: float = 0.95) -> LabeledThresholds:
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(labels)
    if (
        values.ndim != 1
        or values.shape != truth.shape
        or not np.isfinite(values).all()
        or not np.all((truth == 0) | (truth == 1))
        or len(np.unique(truth)) != 2
        or not 0 < min_recall <= 1
    ):
        raise ValueError(
            "Labeled calibration requires finite scores, both binary classes and recall in (0, 1]"
        )
    order = np.argsort(-values, kind="stable")
    ranked = values[order]
    endpoints = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    true_positives = np.cumsum(truth[order])[endpoints]
    positives = int(truth.sum())
    f1 = 2 * true_positives / (positives + endpoints + 1)
    best = int(np.argmax(f1))
    at_recall = int(np.searchsorted(true_positives / positives, min_recall))
    return LabeledThresholds(
        float(ranked[endpoints[best]]), float(f1[best]), float(ranked[endpoints[at_recall]])
    )


@overload
def normalize(score: float, threshold: float) -> float: ...


@overload
def normalize(score: NDArray[np.float32], threshold: float) -> NDArray[np.float32]: ...


def normalize(score: float | NDArray[np.float32], threshold: float) -> float | NDArray[np.float32]:
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("Calibration threshold must be positive and finite")
    clipped = np.clip(0.5 * score / threshold, 0.0, 1.0)
    return clipped if isinstance(score, np.ndarray) else float(clipped)
