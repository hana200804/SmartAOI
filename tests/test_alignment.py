import cv2
import numpy as np
import pytest

from core.errors import AlignmentError
from core.models import BBox
from vision.alignment import registration
from vision.alignment.registration import AlignmentMethod, AlignmentReference, align, map_bbox_to_image


@pytest.mark.parametrize("method", ["orb", "akaze", "ecc"])
def test_registration_recovers_known_motion(synthetic_board: np.ndarray, method: AlignmentMethod) -> None:
    height, width = synthetic_board.shape[:2]
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), 1.2, 1)
    affine[:, 2] += (9, -7)
    image = cv2.warpAffine(synthetic_board, affine, (width, height))
    result = align(image, synthetic_board, method)
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    recovered = cv2.perspectiveTransform(cv2.transform(corners, affine), result.homography)
    assert np.linalg.norm(recovered - corners, axis=2).max() < 1.5


def test_alignment_rejects_unrelated_noise(synthetic_board: np.ndarray, rng: np.random.Generator) -> None:
    unrelated = rng.integers(0, 256, synthetic_board.shape, dtype=np.uint8)
    with pytest.raises(AlignmentError):
        align(unrelated, synthetic_board)


def test_phase_ecc_fallback(synthetic_board: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    def ambiguous(*args: object) -> None:
        raise AlignmentError("ambiguous")

    monkeypatch.setattr(registration, "_feature_matches", ambiguous)
    monkeypatch.setattr(registration, "_coarse_translation", ambiguous)
    affine = np.float32([[1, 0, 7], [0, 1, -4]])
    image = cv2.warpAffine(synthetic_board, affine, (640, 480))
    result = align(image, synthetic_board)
    assert result.method == "phase+ecc"
    np.testing.assert_allclose(result.homography[:2, 2], [-7, 4], atol=0.2)


def test_low_texture_template_fallback() -> None:
    gray = np.full((220, 240), 61, dtype=np.uint8)
    cv2.circle(gray, (145, 90), 18, 89, -1)
    cv2.ellipse(gray, (85, 140), (12, 25), 20, 0, 360, 34, -1)
    golden = cv2.cvtColor(cv2.GaussianBlur(gray, (31, 31), 7), cv2.COLOR_GRAY2BGR)
    image = cv2.warpAffine(golden, np.float32([[1, 0, 8], [0, 1, -5]]), (240, 220))
    result = align(image, golden)
    assert result.method == "template"
    np.testing.assert_allclose(result.homography, [[1, 0, -8], [0, 1, 5], [0, 0, 1]])


def test_exact_alignment_reuses_orb_features_without_ecc(
    synthetic_board: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_refinement(*args: object) -> np.ndarray:
        pytest.fail("An exact feature warp does not need ECC")

    monkeypatch.setattr(registration, "_ecc", unexpected_refinement)
    reference = AlignmentReference(synthetic_board)
    keypoints, descriptors = reference.features("orb")
    for _ in range(2):
        result = align(synthetic_board, reference)
        assert result.method == "orb"
        np.testing.assert_array_equal(result.warped, synthetic_board)
        reused_points, reused_descriptors = reference.features("orb")
        assert keypoints is reused_points and descriptors is reused_descriptors
    assert AlignmentReference(synthetic_board).features("orb")[1] is not descriptors


def test_coarse_refinement_falls_back_when_structure_cannot_verify_it(
    synthetic_board: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = cv2.add(synthetic_board, (3, 3, 3, 0))
    original_verify = registration.validate_structure
    original_ecc = registration._ecc
    checks = []

    def coarse(gray: np.ndarray, reference: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        return matrix

    def verify(
        warped: np.ndarray,
        reference: np.ndarray,
        anchors: np.ndarray | None,
        matrix: np.ndarray,
        *,
        verification_limit_px: float = 1.5,
    ) -> bool:
        if verification_limit_px < 1.5:
            checks.append("inconclusive coarse check")
            return False
        return original_verify(warped, reference, anchors, matrix)

    def full_ecc(gray: np.ndarray, reference: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        checks.append("full ECC")
        return original_ecc(gray, reference, matrix)

    monkeypatch.setattr(registration, "_coarse_ecc", coarse)
    monkeypatch.setattr(registration, "validate_structure", verify)
    monkeypatch.setattr(registration, "_ecc", full_ecc)
    result = align(image, synthetic_board)
    assert checks == ["inconclusive coarse check", "full ECC"]
    assert result.method in ("orb", "orb+ecc")
    coverage = cv2.warpPerspective(
        np.full(image.shape[:2], 255, np.uint8), result.homography, image.shape[1::-1]
    )
    np.testing.assert_array_equal(result.footprint, cv2.compare(coverage, 255, cv2.CMP_EQ))


def test_map_bbox_to_input() -> None:
    matrix = np.float64([[1, 0, -9], [0, 1, 7], [0, 0, 1]])
    assert map_bbox_to_image(BBox(100, 120, 15, 21), matrix) == BBox(109, 113, 15, 21)
