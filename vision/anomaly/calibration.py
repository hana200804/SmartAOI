"""Select image thresholds and map the calibrated raw threshold to 0.5."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class LabeledThresholds:
    f1_threshold: float
    f1_max: float
    recall_threshold: float


def normal_threshold(scores: ArrayLike, percentile: float = 95.0) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Normal calibration requires finite, nonnegative scores")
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
