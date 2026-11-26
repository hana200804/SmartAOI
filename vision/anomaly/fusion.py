"""Calibrated PatchCore and registered golden evidence for VisA PCB2."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from core.errors import AlignmentError, InferenceError
from vision.alignment.registration import align
from vision.anomaly.calibration import NormalScoreCalibration
from vision.preprocessing.filters import gaussian_denoise, to_gray


@dataclass(frozen=True)
class GoldenBlobScore:
    """Largest tolerance-difference blob as a fraction of the visible board ROI."""

    reference: np.ndarray
    roi: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        shape = self.reference.shape
        if (
            len(shape) != 3
            or min(shape[:2]) < 2
            or shape[2] != 3
            or any(
                array.shape != shape or array.dtype != np.uint8
                for array in (self.reference, self.lower, self.upper)
            )
            or self.roi.shape != shape[:2]
            or self.roi.dtype != np.bool_
            or not self.roi.any()
            or np.any(self.lower > self.upper)
        ):
            raise ValueError("Invalid golden fusion reference, tolerances or ROI")

    def score(self, image: np.ndarray) -> float:
        height, width = self.reference.shape[:2]
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(resized, (7, 7), 1.4)
        reference = cv2.GaussianBlur(self.reference, (7, 7), 1.4)
        small = cv2.resize(to_gray(blurred), (96, 72), interpolation=cv2.INTER_AREA)
        patch = cv2.resize(to_gray(reference), (96, 72), interpolation=cv2.INTER_AREA)[18:54, 24:72]
        coarse = [
            cv2.matchTemplate(view, patch, cv2.TM_CCOEFF_NORMED).max()
            for view in (small, cv2.rotate(small, cv2.ROTATE_180))
        ]
        errors = []
        for rotated in sorted((False, True), key=lambda index: -coarse[index]):
            oriented = cv2.rotate(blurred, cv2.ROTATE_180) if rotated else blurred
            try:
                outcome = align(oriented, reference)
            except AlignmentError as error:
                errors.append(str(error))
                continue
            break
        else:
            raise AlignmentError("Both golden orientations rejected: " + " | ".join(errors))

        coverage = cv2.warpPerspective(
            np.full((height, width), 255, np.uint8), outcome.homography, (width, height)
        )
        visible = self.roi & cv2.erode(
            (coverage == 255).astype(np.uint8), np.ones((13, 13), np.uint8)
        ).astype(bool)
        area = int(visible.sum())
        if area < 0.90 * self.roi.sum():
            raise AlignmentError("Insufficient overlap across the golden fusion ROI")
        original = cv2.rotate(resized, cv2.ROTATE_180) if rotated else resized
        aligned = gaussian_denoise(cv2.warpPerspective(original, outcome.homography, (width, height)))
        diff = cv2.max(cv2.subtract(aligned, self.upper), cv2.subtract(self.lower, aligned)).max(axis=2)
        mask = cv2.morphologyEx(
            ((diff >= 25) & visible).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return max((cv2.contourArea(contour) for contour in contours), default=0.0) / area


@dataclass(frozen=True)
class GoldenFusion:
    """Combine the independently calibrated scores and calibrate their mixture."""

    golden: GoldenBlobScore
    golden_calibration: NormalScoreCalibration
    calibration: NormalScoreCalibration
    weight: float

    def __post_init__(self) -> None:
        if not 0 < self.weight < 1:
            raise ValueError("Golden fusion weight must be between zero and one")

    def raw_score(self, image: np.ndarray, normalized_patch_score: float) -> float:
        raw_golden = self.golden.score(image)
        if not isfinite(raw_golden) or not 0 <= raw_golden <= 1:
            raise InferenceError("Invalid golden fusion score")
        return (1 - self.weight) * normalized_patch_score + self.weight * self.golden_calibration.normalize(
            raw_golden
        )
