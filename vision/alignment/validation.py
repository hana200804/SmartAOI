"""Check a registration against local structure independent of its feature matches."""

import cv2
import numpy as np

from core.errors import AlignmentError

_CORNER_RESIDUAL_LIMIT_PX = 1.5
_WINDOW = 31
_MARGIN = 24


class StructuralMismatch(AlignmentError):
    """A warp whose residual motion is supported by consistent local tracks."""

    def __init__(self, drift: float, anchors: np.ndarray, tracked: np.ndarray) -> None:
        super().__init__(f"Registered structure has excessive residual motion ({drift:.2f} px)")
        self.anchors = anchors
        self.tracked = tracked


def structural_anchors(gray: np.ndarray) -> np.ndarray | None:
    return cv2.goodFeaturesToTrack(gray, 150, 0.015, min(gray.shape) / 20, blockSize=7)


def _residual_homography(
    reference: np.ndarray, warped: np.ndarray, anchors: np.ndarray, matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    height, width = reference.shape
    source_points = cv2.perspectiveTransform(anchors, np.linalg.inv(matrix))
    inside = (
        ((source_points > _MARGIN) & (source_points < [width - _MARGIN, height - _MARGIN]))
        & ((anchors > _MARGIN) & (anchors < [width - _MARGIN, height - _MARGIN]))
    ).all(axis=(1, 2))
    anchors = anchors[inside]
    if len(anchors) < 8:
        return None

    settings = {
        "winSize": (_WINDOW, _WINDOW),
        "maxLevel": 0,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.015),
    }
    tracked, forward_ok, error = cv2.calcOpticalFlowPyrLK(reference, warped, anchors, None, **settings)
    valid = (forward_ok[:, 0] != 0) & (error[:, 0] < 35)
    anchors, tracked = anchors[valid], tracked[valid]
    if len(anchors) < 8:
        return None
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(warped, reference, tracked, None, **settings)
    valid = (backward_ok[:, 0] != 0) & (np.linalg.norm(back[:, 0] - anchors[:, 0], axis=1) < 0.3)
    anchors, tracked = anchors[valid], tracked[valid]
    if len(anchors) < 8:
        return None

    residual, mask = cv2.findHomography(anchors, tracked, cv2.RANSAC, 0.35)
    if residual is None or mask is None:
        return None
    inliers = mask[:, 0] != 0
    accepted = anchors[inliers]
    if len(accepted) < max(8, 0.67 * len(anchors)):
        return None
    if cv2.contourArea(cv2.convexHull(accepted)) < 0.06 * height * width:
        return None
    return residual, accepted, tracked[inliers]


def validate_structure(
    warped: np.ndarray,
    reference: np.ndarray,
    anchors: np.ndarray | None,
    matrix: np.ndarray,
    *,
    verification_limit_px: float = _CORNER_RESIDUAL_LIMIT_PX,
) -> bool:
    """Reject coherent residual motion and report whether local tracks verified the warp."""
    if anchors is None:
        return False
    estimate = _residual_homography(reference, warped, anchors, matrix)
    if estimate is None:
        return False
    residual, accepted, tracked = estimate
    height, width = reference.shape
    w, h = width - 1, height - 1
    corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    mapped = cv2.perspectiveTransform(corners, residual)
    drift = float(np.linalg.norm(mapped - corners, axis=2).max())
    if drift <= _CORNER_RESIDUAL_LIMIT_PX:
        return drift <= verification_limit_px
    predicted = cv2.perspectiveTransform(accepted, residual)
    track_error = float(np.quantile(np.linalg.norm(predicted - tracked, axis=2), 0.90))
    # The fit has subpixel noise. Require evidence beyond that noise to reject a warp.
    if not np.isfinite(drift) or drift > _CORNER_RESIDUAL_LIMIT_PX + track_error:
        raise StructuralMismatch(drift, accepted, tracked)
    return False
