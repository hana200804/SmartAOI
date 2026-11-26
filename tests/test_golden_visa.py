from pathlib import Path

import cv2
import numpy as np
import pytest

from evaluation.golden_eval_visa import (
    FAILURE_SCORE,
    MAX_FRR,
    Sample,
    choose_variant,
    fit_golden,
    normal_threshold,
    ranking_metrics,
)
from vision.preprocessing.image_io import save_image


def test_normal_calibration_reject_budget_and_ties() -> None:
    scores = np.linspace(0, 1, 20)
    threshold = normal_threshold(scores)
    assert threshold == scores[-2]
    assert (scores > threshold).mean() == MAX_FRR
    tied = np.repeat(0.2, 20)
    assert normal_threshold(tied) == 0.2
    assert normal_threshold(np.r_[scores[:-1], FAILURE_SCORE]) == scores[-2]
    assert normal_threshold(np.r_[scores[:-2], FAILURE_SCORE, FAILURE_SCORE]) is None
    selected, variants = choose_variant(np.column_stack((scores, tied, scores)))
    assert selected == 1
    assert variants[selected]["cross_validated_normal_frr"] == 0


def test_ranking_metrics_preserve_score_ties() -> None:
    scores = np.array([0.1, 0.5, 0.5, 0.9])
    labels = np.array([False, False, True, True])
    metrics = ranking_metrics(scores, labels)
    assert metrics["auroc"] == pytest.approx(0.875)
    assert metrics["f1_max_selected_on_test"] == pytest.approx(0.8)
    assert ranking_metrics(scores[~labels], labels[~labels])["auroc"] is None


def test_registered_median_and_rotated_heatmap(tmp_path: Path, rng: np.random.Generator) -> None:
    image = np.full((256, 360, 3), 35, np.uint8)
    image[40:202, 48:313] = (180, 85, 20)
    for x, y in rng.integers((62, 54), (297, 187), size=(60, 2)):
        color = tuple(int(level) for level in rng.integers(60, 240, size=3))
        cv2.circle(image, (x, y), int(rng.integers(2, 7)), color, -1)
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, -3]]), (360, 256))
    marked = image.copy()
    marked[130:146, 190:207] = 245
    samples = []
    for index, normal in enumerate((image, cv2.rotate(shifted, cv2.ROTATE_180), marked)):
        path = tmp_path / f"{index}.png"
        save_image(path, normal)
        samples.append(Sample(path, None, False))
    model, metrics = fit_golden(samples, 3)
    assert metrics["rotated_180"] == 1
    good, _, _, _, _ = model.measure(image)
    defective, heat, roi, _, flipped = model.measure(cv2.rotate(marked, cv2.ROTATE_180))
    assert flipped
    assert defective[0] > good[0]
    x, y = int((359 - 198) * 512 / 360), int((255 - 137) * heat.shape[0] / 256)
    assert roi[y, x] and heat[y, x] > 0.4
