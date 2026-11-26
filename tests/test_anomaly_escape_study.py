"""Guard the VisA escape study's split and fail-safe verdicts."""

from pathlib import Path

import numpy as np
import pytest

from core.models import Verdict
from evaluation.anomaly_escape_study import Evidence, PatchScores, fit_rules, split_labeled
from evaluation.anomaly_eval_visa import Sample


def test_labeled_split_is_disjoint_stratified_and_repeatable() -> None:
    samples = [Sample(Path(f"{label}-{i}.jpg"), None, label) for label in (False, True) for i in range(10)]
    validation, test = split_labeled(samples)
    assert split_labeled(samples) == (validation, test)
    assert set(validation).isdisjoint(test)
    assert set(validation + test) == set(samples)
    assert sum(row.anomalous for row in validation) == 4
    assert sum(not row.anomalous for row in validation) == 4


@pytest.mark.parametrize(("patch_score", "baseline_verdict"), [(0.0, Verdict.PASS), (10.0, Verdict.FAIL)])
def test_golden_alignment_error_always_holds_fused_verdict(
    patch_score: float, baseline_verdict: Verdict
) -> None:
    calibration = [
        Evidence(PatchScores(score, (score, score)), np.full(3, score / 2))
        for score in np.linspace(0.1, 0.9, 10).tolist()
    ]
    rules, _ = fit_rules(calibration, small_count=5)
    unresolved = Evidence(PatchScores(patch_score, (patch_score, patch_score)), None)
    assert rules["baseline"].verdict(unresolved) == baseline_verdict
    assert rules["golden_fusion"].verdict(unresolved) == Verdict.REVIEW
