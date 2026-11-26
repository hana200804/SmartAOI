"""Register a PCB image in the coordinate frame of its golden template."""

from dataclasses import dataclass
from functools import cached_property
from math import ceil, floor
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from core.errors import AlignmentError
from core.models import BBox
from vision.alignment.validation import StructuralMismatch, structural_anchors, validate_structure
from vision.preprocessing.filters import to_gray
from vision.preprocessing.image_io import validate_image

AlignmentMethod = Literal["none", "orb", "akaze", "ecc"]


@dataclass(frozen=True)
class AlignmentResult:
    warped: np.ndarray
    homography: np.ndarray
    inliers: int
    inlier_ratio: float
    reproj_error_px: float | None
    method: str
    elapsed_ms: float
    footprint: np.ndarray | None = None


@dataclass(frozen=True)
class _CheckedWarp:
    gray: np.ndarray
    footprint: np.ndarray
    correlation: float


def _feature_detector(method: str) -> cv2.Feature2D:
    return cv2.ORB_create(nfeatures=2000) if method == "orb" else cv2.AKAZE_create()


@dataclass(frozen=True, eq=False)
class AlignmentReference:
    """Data derived from a single golden image for repeated registrations."""

    image: np.ndarray

    @cached_property
    def gray(self) -> np.ndarray:
        return to_gray(self.image)

    @cached_property
    def anchors(self) -> np.ndarray | None:
        return structural_anchors(self.gray)

    @cached_property
    def _orb(self) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]:
        return _feature_detector("orb").detectAndCompute(self.gray, None)

    @cached_property
    def _akaze(self) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]:
        return _feature_detector("akaze").detectAndCompute(self.gray, None)

    def features(self, method: str) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]:
        return self._orb if method == "orb" else self._akaze


def _checked_warp(
    image: np.ndarray, golden: np.ndarray, matrix: np.ndarray, min_correlation: float
) -> _CheckedWarp:
    """Reject transforms that fold, lose coverage, or disagree photometrically."""
    height, width = golden.shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    if not np.isfinite(matrix).all():
        raise AlignmentError("Non-finite homography")
    denominators = corners @ matrix[2, :2] + matrix[2, 2]
    if np.any(denominators <= 0) or denominators.max() > 1.35 * denominators.min():
        raise AlignmentError("Homography has excessive perspective distortion")
    mapped = cv2.perspectiveTransform(corners[None], matrix)[0]
    edge_ratios = np.linalg.norm(np.roll(mapped, -1, axis=0) - mapped, axis=1) / [
        width,
        height,
        width,
        height,
    ]
    area_ratio = cv2.contourArea(mapped, oriented=True) / (width * height)
    if (
        not cv2.isContourConvex(mapped)
        or not 0.75 <= area_ratio <= 1.30
        or np.any((edge_ratios < 0.75) | (edge_ratios > 1.30))
    ):
        raise AlignmentError("Homography flips or excessively distorts the board")
    coverage = cv2.warpPerspective(np.full((height, width), 255, np.uint8), matrix, (width, height))
    valid = cv2.compare(coverage, 255, cv2.CMP_EQ)
    if cv2.countNonZero(valid) < 0.80 * width * height:
        raise AlignmentError("Insufficient overlap after registration")
    warped = cv2.warpPerspective(image, matrix, (width, height))
    correlation = cv2.computeECC(golden, warped, valid)
    if not np.isfinite(correlation) or correlation < min_correlation:
        raise AlignmentError(f"Registered image correlation is too low ({correlation:.3f})")
    return _CheckedWarp(warped, valid, correlation)


def _coarse_translation(image: np.ndarray, golden: np.ndarray) -> tuple[np.ndarray, float]:
    """Find a distinct match for an interior patch when keypoints are sparse."""
    height, width = golden.shape
    margin_y, margin_x = max(1, height // 8), max(1, width // 8)
    patch = golden[margin_y:-margin_y, margin_x:-margin_x]
    if not patch.size or cv2.meanStdDev(patch)[1].item() < 2.0:
        raise AlignmentError("Insufficient texture for template registration")
    scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    scores[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = -1
    if peak - cv2.minMaxLoc(scores)[1] < 0.01:
        raise AlignmentError("Ambiguous template registration peak")
    return np.array([[1, 0, margin_x - x], [0, 1, margin_y - y], [0, 0, 1]], np.float64), peak


def _ecc(
    image: np.ndarray, golden: np.ndarray, matrix: np.ndarray, *, max_iterations: int = 50
) -> np.ndarray:
    # ECC estimates the inverse sampling transform (golden to input).
    inverse = np.linalg.inv(matrix).astype(np.float32)
    _, inverse = cv2.findTransformECC(
        golden,
        image,
        inverse,
        cv2.MOTION_HOMOGRAPHY,
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, max_iterations, 1e-5),
    )
    matrix = np.linalg.inv(inverse).astype(np.float64)
    return matrix / matrix[2, 2]


def _coarse_ecc(image: np.ndarray, golden: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Run ECC at reduced resolution and lift the pixel-centred transform."""
    height, width = golden.shape
    shape = round(width * 0.75), round(height * 0.75)
    sx, sy = shape[0] / width, shape[1] / height
    scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    unscale = np.linalg.inv(scale)
    small_image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    small_golden = cv2.resize(golden, shape, interpolation=cv2.INTER_AREA)
    return unscale @ _ecc(small_image, small_golden, scale @ matrix @ unscale, max_iterations=3) @ scale


def _phase_ecc(image: np.ndarray, golden: np.ndarray) -> tuple[np.ndarray, _CheckedWarp]:
    """Use a near-identity phase estimate to seed ECC when feature matching fails."""
    height, width = golden.shape
    corners = cv2.goodFeaturesToTrack(golden, 100, 0.01, 10)
    if corners is None or cv2.contourArea(cv2.convexHull(corners)) < 0.02 * width * height:
        raise AlignmentError("Insufficient spatial texture for phase/ECC registration")
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(
        cv2.GaussianBlur(image.astype(np.float32), (5, 5), 0),
        cv2.GaussianBlur(golden.astype(np.float32), (5, 5), 0),
        window,
    )
    if not (response >= 0.15 and abs(dx) <= width / 8 and abs(dy) <= height / 8):
        raise AlignmentError(f"Weak or out-of-range phase estimate ({response:.3f})")
    initial = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
    matrix = _ecc(image, golden, initial)
    return matrix, _checked_warp(image, golden, matrix, 0.90)


def _feature_matches(
    image: np.ndarray, golden: AlignmentReference, method: str, ratio_test: float
) -> tuple[np.ndarray, np.ndarray]:
    keypoints, descriptors = _feature_detector(method).detectAndCompute(image, None)
    ref_keypoints, ref_descriptors = golden.features(method)
    if descriptors is None or ref_descriptors is None:
        raise AlignmentError("No registration descriptors")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = [
        entries[0]
        for entries in matcher.knnMatch(descriptors, ref_descriptors, k=2)
        if len(entries) == 2 and entries[0].distance < ratio_test * entries[1].distance
    ]
    # Repeated board patterns can otherwise count the same reference point multiple times.
    unique = {}
    for match in sorted(matches, key=lambda match: match.distance):
        unique.setdefault(match.trainIdx, match)
    source = np.float32([keypoints[m.queryIdx].pt for m in unique.values()])
    target = np.float32([ref_keypoints[m.trainIdx].pt for m in unique.values()])
    return source, target


def _reprojection_error(source: np.ndarray, target: np.ndarray, matrix: np.ndarray) -> float:
    mapped = cv2.perspectiveTransform(source[None], matrix)[0]
    return float(np.sqrt(np.square(mapped - target).sum(axis=1).mean()))


def _near_identity(matrix: np.ndarray, shape: tuple[int, ...]) -> bool:
    height, width = shape
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    shift = cv2.perspectiveTransform(corners, matrix) - corners
    return bool(np.linalg.norm(shift, axis=2).max() <= 8)


def _small_local_differences(checked: _CheckedWarp, reference: np.ndarray) -> bool:
    """Reserve coarse refinement for low-contrast differences within a local edge band."""
    kernel = np.ones((5, 5), np.uint8)
    interior = cv2.erode(checked.footprint, kernel)
    brighter = cv2.subtract(checked.gray, cv2.dilate(reference, kernel))
    darker = cv2.subtract(cv2.erode(reference, kernel), checked.gray)
    _, max_difference, _, _ = cv2.minMaxLoc(cv2.max(brighter, darker), mask=interior)
    return max_difference <= 32


def _verified_similarity(
    gray: np.ndarray, reference: AlignmentReference, matrix: np.ndarray, rejection: StructuralMismatch
) -> tuple[np.ndarray, _CheckedWarp] | None:
    """Try translation, rotation and uniform scale when the projective fit is unstable."""
    source = cv2.perspectiveTransform(rejection.tracked, np.linalg.inv(matrix))
    similarity, mask = cv2.estimateAffinePartial2D(
        source, rejection.anchors, method=cv2.RANSAC, ransacReprojThreshold=0.35
    )
    if similarity is None or mask is None or np.count_nonzero(mask) < 0.8 * len(source):
        return None
    candidate = np.vstack((similarity, [0, 0, 1]))
    try:
        checked = _checked_warp(gray, reference.gray, candidate, 0.82)
        if validate_structure(checked.gray, reference.gray, reference.anchors, candidate):
            return candidate, checked
    except AlignmentError:
        pass
    return None


def align(
    image: np.ndarray,
    golden: np.ndarray | AlignmentReference,
    method: AlignmentMethod = "orb",
    *,
    ratio_test: float = 0.75,
    ransac_threshold_px: float = 3.0,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.35,
    max_reproj_error_px: float = 2.5,
    ecc_refine: bool = True,
) -> AlignmentResult:
    """Return the image-to-golden transform or raise if no method passes its quality gates."""
    start = perf_counter()
    template = golden if isinstance(golden, AlignmentReference) else AlignmentReference(golden)
    validate_image(template.image)
    height, width = template.image.shape[:2]
    validate_image(image, (width, height))
    identity = np.eye(3)
    if method == "none":
        return AlignmentResult(image, identity, 0, 0.0, None, method, (perf_counter() - start) * 1000)
    if method not in ("orb", "akaze", "ecc"):
        raise AlignmentError(f"Unknown registration method: {method}")

    gray, reference = to_gray(image), template.gray
    used_method: str = method
    feature_candidate: tuple[np.ndarray, _CheckedWarp, float] | None = None
    structure_verified = False
    if method == "ecc":
        try:
            try:
                coarse, peak = _coarse_translation(gray, reference)
                if peak >= 0.5:
                    identity = coarse
            except AlignmentError:
                pass
            matrix = _ecc(gray, reference, identity)
            checked = _checked_warp(gray, reference, matrix, 0.82)
        except (AlignmentError, cv2.error, np.linalg.LinAlgError) as exc:
            raise AlignmentError(f"ECC registration failed: {exc}") from exc
        inliers, ratio, error = 0, 0.0, None
    else:
        try:
            source, target = _feature_matches(gray, template, method, ratio_test)
            if len(source) < max(4, min_inliers):
                raise AlignmentError(f"Only {len(source)} distinct registration matches")
            matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, ransac_threshold_px)
            if matrix is None or mask is None:
                raise AlignmentError("RANSAC could not estimate a homography")
            selected = mask.ravel().astype(bool)
            inliers = int(selected.sum())
            ratio = inliers / len(source)
            if inliers < max(4, min_inliers) or ratio < min_inlier_ratio:
                raise AlignmentError(f"Too few registration inliers ({inliers}/{len(source)})")
            source, target = source[selected], target[selected]
            if cv2.contourArea(cv2.convexHull(target)) < 0.02 * width * height:
                raise AlignmentError("Registration inliers are confined to a small part of the board")
            error = _reprojection_error(source, target, matrix)
            if error > max_reproj_error_px or not np.isfinite(error):
                raise AlignmentError(f"Registration reprojection error is too high ({error:.2f} px)")
            checked = _checked_warp(gray, reference, matrix, 0.75)
        except (AlignmentError, cv2.error) as feature_error:
            try:
                matrix, peak = _coarse_translation(gray, reference)
                if peak < 0.82:
                    raise AlignmentError(f"Template registration peak is too low ({peak:.3f})")
                checked = _checked_warp(gray, reference, matrix, 0.82)
                used_method = "template"
            except (AlignmentError, cv2.error) as template_error:
                try:
                    matrix, checked = _phase_ecc(gray, reference)
                    used_method = "phase+ecc"
                except (AlignmentError, cv2.error, np.linalg.LinAlgError) as exc:
                    raise AlignmentError(
                        f"{method} registration failed: {feature_error}; template: {template_error}; "
                        f"phase/ECC: {exc}"
                    ) from exc
            inliers, ratio, error = 0, 0.0, None
        else:
            # ECC cannot improve a feature warp already equal to the reference pixels.
            exact_match = checked.correlation >= 0.9999 and np.array_equal(checked.gray, reference)
            if ecc_refine and not exact_match:
                refinements = (_ecc,)
                if (
                    min(reference.shape) >= 256
                    and checked.correlation >= 0.95
                    and _near_identity(matrix, reference.shape)
                    and _small_local_differences(checked, reference)
                ):
                    refinements = (_coarse_ecc, _ecc)
                for refine in refinements:
                    try:
                        refined = refine(gray, reference, matrix)
                        refined_warp = _checked_warp(gray, reference, refined, 0.75)
                        refined_error = _reprojection_error(source, target, refined)
                        if not (
                            refined_error <= max_reproj_error_px
                            and refined_warp.correlation >= checked.correlation
                        ):
                            continue
                        if refine is _coarse_ecc:
                            structure_verified = validate_structure(
                                refined_warp.gray,
                                reference,
                                template.anchors,
                                refined,
                                verification_limit_px=0.6,
                            )
                            if not structure_verified:
                                continue
                            used_method = f"{method}+ecc-coarse"
                        else:
                            feature_candidate = matrix, checked, error
                            used_method = f"{method}+ecc"
                        matrix, checked, error = refined, refined_warp, refined_error
                        break
                    except (AlignmentError, cv2.error, np.linalg.LinAlgError):
                        continue  # Preserve the feature transform if no refinement passes.

    try:
        anchors = template.anchors
        try:
            if not structure_verified:
                validate_structure(checked.gray, reference, anchors, matrix)
        except StructuralMismatch as rejected:
            if method == "ecc":
                raise
            similarity = _verified_similarity(gray, template, matrix, rejected)
            if similarity is not None:
                matrix, checked = similarity
                used_method = "similarity"
                inliers, ratio, error = 0, 0.0, None
            elif feature_candidate is not None:
                matrix, checked, error = feature_candidate
                if not validate_structure(checked.gray, reference, anchors, matrix):
                    raise rejected
                used_method = method
            else:
                raise
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise AlignmentError(f"Could not verify registered structure: {exc}") from exc
    warped = cv2.warpPerspective(image, matrix, (width, height))
    return AlignmentResult(
        warped, matrix, inliers, ratio, error, used_method, (perf_counter() - start) * 1000, checked.footprint
    )


def map_bbox_to_image(bbox_in_golden: BBox, H_image_to_golden: np.ndarray) -> BBox:
    """Enclose the inverse projection of a golden-frame box in input pixels."""
    x1, y1, x2, y2 = bbox_in_golden.xyxy
    corners = np.float64([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
    mapped = cv2.perspectiveTransform(corners, np.linalg.inv(H_image_to_golden))[0]
    # Avoid expansion by one pixel for integer transforms with floating-point roundoff.
    left, top = (floor(value + 1e-8) for value in mapped.min(axis=0))
    right, bottom = (ceil(value - 1e-8) for value in mapped.max(axis=0))
    return BBox(left, top, right - left, bottom - top)
