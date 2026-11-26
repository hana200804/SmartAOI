from pathlib import Path

import cv2
import numpy as np
import pytest

from core.decision_engine import DecisionEngine
from core.errors import ErrorCode, ImageInvalidError
from core.models import BBox, DefectSource, InspectionContext, Verdict
from core.recipe import ROI, DecisionRules, Recipe
from evaluation.common_metrics import match_boxes
from evaluation.golden_eval_deeppcb import center_hits, expand_box
from vision.alignment import registration
from vision.golden.inspector import MIN_ROI_COVERAGE, GoldenSampleInspector
from vision.golden.library import GoldenLibrary
from vision.golden.ssim import ssim
from vision.preprocessing.image_io import load_image, save_image

CONTEXT = InspectionContext("TEST")


@pytest.fixture
def library(tmp_path: Path, synthetic_board: np.ndarray) -> GoldenLibrary:
    path = tmp_path / "golden.png"
    save_image(path, synthetic_board)
    return GoldenLibrary(path)


def _bright_blob(image: np.ndarray) -> np.ndarray:
    modified = image.copy()
    modified[100:122, 180:207] = 250
    return modified


def test_golden_library(tmp_path: Path, library: GoldenLibrary, synthetic_board: np.ndarray) -> None:
    library_dir = tmp_path / "fov"
    library_dir.mkdir()
    specific = _bright_blob(synthetic_board)
    save_image(library_dir / "góc.bmp", specific)
    references = GoldenLibrary(library.default_golden_path, library_dir)
    first = references.get("góc")
    assert first is references.get("góc")
    assert not first.flags.writeable
    assert np.array_equal(first, specific)
    assert np.array_equal(references.get("unknown"), synthetic_board)
    with pytest.raises(ImageInvalidError):
        GoldenLibrary(library_dir=library_dir).get("unknown")


def test_structural_alignment_failure_routes_to_review(
    library: GoldenLibrary, synthetic_board: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    offset = np.float64([[1, 0, 2.5], [0, 1, -0.5], [0, 0, 1]])
    monkeypatch.setattr(registration, "_ecc", lambda *_: offset)
    output = GoldenSampleInspector(library, [], "ecc").inspect(synthetic_board, CONTEXT)
    assert not output.ok
    assert output.error_code == ErrorCode.ALIGNMENT_FAILED
    assert output.error is not None and "excessive residual motion" in output.error
    decision = DecisionEngine().decide([output], DecisionRules(on_system_error="REVIEW"))
    assert decision.verdict is Verdict.REVIEW
    assert decision.error_code == ErrorCode.ALIGNMENT_FAILED


def test_identical_and_small_noise(
    library: GoldenLibrary, synthetic_board: np.ndarray, rng: np.random.Generator
) -> None:
    inspector = GoldenSampleInspector(library, [], "none")
    noisy = np.clip(synthetic_board.astype(np.int16) + rng.normal(0, 3, synthetic_board.shape), 0, 255)
    clean = inspector.inspect(synthetic_board, CONTEXT)
    assert clean.ok and not clean.defects
    assert clean.extra["ssim"] == pytest.approx(1)
    assert clean.anomaly_map is not None
    assert not clean.anomaly_map.any()
    output = inspector.inspect(noisy.astype(np.uint8), CONTEXT)
    assert output.ok and not output.defects


def test_ssim_map() -> None:
    x, y = np.zeros((21, 19), np.uint8), np.full((21, 19), 255, np.uint8)
    mean, similarity = ssim(x, y)
    assert similarity.dtype == np.float32 and similarity.shape == x.shape
    assert mean == pytest.approx(0.01**2 / (1 + 0.01**2), rel=1e-4)


def test_material_polarity(library: GoldenLibrary, synthetic_board: np.ndarray) -> None:
    image = _bright_blob(synthetic_board)
    image[280:286, 220:250] = (40, 70, 30)
    output = GoldenSampleInspector(library, [], "none", edge_tolerance_px=0).inspect(image, CONTEXT)
    assert output.ok
    findings = {defect.defect_type: defect for defect in output.defects}
    assert findings.keys() == {"extra_material", "missing_material"}
    for defect_type, (x, y) in {"extra_material": (193, 111), "missing_material": (235, 283)}.items():
        finding = findings[defect_type]
        x1, y1, x2, y2 = finding.bbox.xyxy
        assert x1 <= x < x2 and y1 <= y < y2
        assert finding.source == DefectSource.GOLDEN
        assert 0 <= finding.confidence <= 1


def test_edge_tolerance_preserves_six_pixel_defects(
    library: GoldenLibrary, synthetic_board: np.ndarray
) -> None:
    shifted = cv2.warpAffine(
        synthetic_board, np.float32([[1, 0, 1], [0, 1, 0]]), (640, 480), borderMode=cv2.BORDER_REPLICATE
    )
    settings = {"diff_threshold": 20, "ssim_threshold": 0.98, "min_defect_area_px": 6, "morph_kernel": 1}
    unbuffered = GoldenSampleInspector(library, [], "none", edge_tolerance_px=0, **settings)
    assert unbuffered.inspect(shifted, CONTEXT).defects
    inspector = GoldenSampleInspector(library, [], "none", **settings)
    default_inspector = GoldenSampleInspector(library, [], "none")
    clean = inspector.inspect(shifted, CONTEXT)
    assert clean.ok and not clean.defects
    clean_default = default_inspector.inspect(shifted, CONTEXT)
    assert clean_default.ok and not clean_default.defects

    shifted[102:108, 190:196] = 255
    shifted[234:240, 299:305] = 0
    output = inspector.inspect(shifted, CONTEXT)
    assert output.ok
    assert len(output.defects) == 2
    default_output = default_inspector.inspect(shifted, CONTEXT)
    assert default_output.ok
    assert {finding.defect_type for finding in default_output.defects} == {
        "extra_material",
        "missing_material",
    }
    for finding in output.defects:
        bright = finding.defect_type == "extra_material"
        assert finding.defect_type in ("extra_material", "missing_material")
        x, y = (193, 105) if bright else (302, 237)
        x1, y1, x2, y2 = finding.bbox.xyxy
        assert x1 <= x < x2 and y1 <= y < y2
        assert 4 <= finding.bbox.w <= 8 and 4 <= finding.bbox.h <= 8
        assert (finding.extra["mean_signed_diff"] > 0) == bright


def test_shifted_defect_box_and_map(library: GoldenLibrary, synthetic_board: np.ndarray) -> None:
    shifted = cv2.warpAffine(_bright_blob(synthetic_board), np.float32([[1, 0, 13], [0, 1, -8]]), (640, 480))
    output = GoldenSampleInspector(library, [], "orb").inspect(shifted, CONTEXT)
    assert output.ok, output.error
    assert len(output.defects) == 1
    actual = output.defects[0].bbox
    expected = BBox(193, 92, 27, 22)
    assert all(abs(a - b) <= 2 for a, b in zip(actual.xyxy, expected.xyxy, strict=True))
    assert output.anomaly_map is not None and output.anomaly_map.shape == shifted.shape[:2]
    assert output.anomaly_map.dtype == np.float32
    assert output.anomaly_map[103, 206] > 0.5


def test_rois_from_recipe(tmp_path: Path, synthetic_board: np.ndarray) -> None:
    save_image(tmp_path / "golden.png", synthetic_board)
    board = _bright_blob(synthetic_board)
    rois = [
        ROI(name="included", x=0, y=0, w=90, h=80),
        ROI(name="disabled", x=170, y=90, w=50, h=50, enabled=False),
    ]
    recipe = Recipe(name="TEST", golden_image="golden.png", rois=rois, alignment="none", image_width=640)
    first = GoldenSampleInspector.from_recipe(recipe, tmp_path)
    output = first.inspect(board, CONTEXT)
    assert output.ok and not output.defects
    recipe.rois[1].enabled = True
    second = GoldenSampleInspector.from_recipe(recipe, tmp_path)
    assert first.version != second.version
    assert [defect.roi_name for defect in second.inspect(board, CONTEXT).defects] == ["disabled"]
    assert second.inspect(board[:, :-1], CONTEXT).error_code == ErrorCode.IMAGE_SIZE_MISMATCH


def test_inspector_fails_safe(
    library: GoldenLibrary, synthetic_board: np.ndarray, rng: np.random.Generator
) -> None:
    inspector = GoldenSampleInspector(library, [], "orb")
    corrupt = inspector.inspect(np.empty((0, 0, 3), np.uint8), CONTEXT)
    failed = inspector.inspect(rng.integers(0, 256, synthetic_board.shape, dtype=np.uint8), CONTEXT)
    assert not corrupt.ok and corrupt.error_code == ErrorCode.IMAGE_INVALID
    assert not failed.ok and failed.error_code == ErrorCode.ALIGNMENT_FAILED


def test_registration_must_cover_enabled_roi(library: GoldenLibrary, synthetic_board: np.ndarray) -> None:
    shifted = cv2.warpAffine(synthetic_board, np.float32([[1, 0, 13], [0, 1, -8]]), (640, 480))
    roi = ROI(name="right_edge", x=620, y=100, w=20, h=100)
    output = GoldenSampleInspector(library, [roi]).inspect(shifted, CONTEXT)
    assert not output.ok and output.error_code == ErrorCode.ALIGNMENT_FAILED
    assert output.extra["roi_coverage"]["right_edge"] < MIN_ROI_COVERAGE


def test_full_image_roi_accepts_small_coverage_loss(
    library: GoldenLibrary, synthetic_board: np.ndarray
) -> None:
    roi = ROI(name="BOARD", x=0, y=0, w=640, h=480)
    inspector = GoldenSampleInspector(library, [roi])
    small_shift = cv2.warpAffine(synthetic_board, np.float32([[1, 0, 3], [0, 1, 0]]), (640, 480))
    output = inspector.inspect(small_shift, CONTEXT)
    assert output.ok and not output.defects
    assert MIN_ROI_COVERAGE <= output.extra["roi_coverage"]["BOARD"] < 1

    large_shift = cv2.warpAffine(synthetic_board, np.float32([[1, 0, 256], [0, 1, 0]]), (640, 480))
    output = inspector.inspect(large_shift, CONTEXT)
    assert not output.ok and output.error_code == ErrorCode.ALIGNMENT_FAILED


def test_deeppcb_match_threshold_and_uniqueness() -> None:
    expected = BBox(0, 0, 100, 10)
    predicted = [BBox(0, 0, 33, 10), expected, expected]
    assert match_boxes(predicted[:1], [expected]) == []
    assert match_boxes(predicted, [expected]) == [(1, 0)]


def test_deeppcb_scoring_views_use_the_same_detections() -> None:
    tight = BBox(13, 14, 4, 2)
    expected = BBox(1, 1, 28, 28)
    assert match_boxes([tight], [expected]) == []
    expanded = expand_box(tight, 28)
    assert expanded == expected
    assert match_boxes([expanded], [expected]) == [(0, 0)]
    assert center_hits([tight, tight, BBox(28, 14, 2, 2)], [expected]) == (1, 2)


@pytest.mark.data
def test_three_deeppcb_pairs() -> None:
    from evaluation.golden_eval_deeppcb import DEFAULT_DATASET, read_split

    if not (DEFAULT_DATASET / "test.txt").is_file():
        pytest.skip("DeepPCB is not downloaded")
    pairs = read_split(DEFAULT_DATASET, "test")[:3]
    assert len(pairs) == 3
    for pair in pairs:
        inspector = GoldenSampleInspector(GoldenLibrary(pair.golden), [], "none")
        image = load_image(pair.image)
        result = inspector.inspect(image, CONTEXT)
        assert result.ok and result.defects
        assert result.anomaly_map is not None and result.anomaly_map.shape == image.shape[:2]
