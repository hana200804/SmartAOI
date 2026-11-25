"""Golden-sample comparison in registered image space."""

import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from core.errors import AlignmentError, ErrorCode, ImageInvalidError, RecipeError, SmartAOIError
from core.interfaces import Inspector
from core.models import BBox, Defect, DefectSource, InspectionContext, InspectorOutput
from core.recipe import ROI, Recipe
from vision.alignment.registration import AlignmentMethod, align, map_bbox_to_image
from vision.golden.library import GoldenLibrary
from vision.golden.ssim import ssim
from vision.preprocessing.filters import gaussian_denoise, to_gray
from vision.preprocessing.image_io import validate_image

logger = logging.getLogger(__name__)
MIN_ROI_COVERAGE = 0.90
SSIM_FOOTPRINT_RADIUS = 6


class GoldenSampleInspector(Inspector):
    name = "golden"

    def __init__(
        self,
        library: GoldenLibrary,
        rois: list[ROI],
        alignment: AlignmentMethod = "orb",
        *,
        diff_threshold: int = 40,
        ssim_threshold: float = 0.80,
        edge_tolerance_px: int = 2,
        min_defect_area_px: int = 20,
        morph_kernel: int = 3,
        ecc_refine: bool = True,
        expected_wh: tuple[int | None, int | None] = (None, None),
    ) -> None:
        if morph_kernel < 1 or morph_kernel % 2 == 0:
            raise ValueError("morph_kernel must be a positive odd integer")
        self._library = library
        self._rois = [roi.model_copy() for roi in rois]
        self._alignment = alignment
        self._ecc_refine = ecc_refine
        self._expected_wh = expected_wh
        self._defaults = ROI(
            name="whole_image",
            x=0,
            y=0,
            w=1,
            h=1,
            diff_threshold=diff_threshold,
            ssim_threshold=ssim_threshold,
            edge_tolerance_px=edge_tolerance_px,
            min_defect_area_px=min_defect_area_px,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        settings = (
            alignment,
            ecc_refine,
            str(library.default_golden_path),
            str(library.library_dir),
            expected_wh,
            morph_kernel,
            self._defaults.model_dump(),
            [roi.model_dump() for roi in self._rois],
        )
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
        self._version = f"golden-cv-1.1+{digest}"

    @classmethod
    def from_recipe(cls, recipe: Recipe, root: Path) -> "GoldenSampleInspector":
        library = GoldenLibrary(
            root / recipe.golden_image if recipe.golden_image is not None else None,
            root / recipe.golden_library if recipe.golden_library is not None else None,
        )
        return cls(
            library,
            recipe.rois,
            recipe.alignment,
            expected_wh=(recipe.image_width, recipe.image_height),
        )

    @property
    def version(self) -> str:
        return self._version

    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        start = perf_counter()
        roi_coverage: dict[str, float] = {}
        try:
            output = self._inspect(image, context, roi_coverage)
        except SmartAOIError as exc:
            output = InspectorOutput(self.name, ok=False, error=str(exc), error_code=exc.code)
        except Exception as exc:
            logger.exception("Unexpected golden inspection error")
            output = InspectorOutput(self.name, ok=False, error=str(exc), error_code=ErrorCode.INTERNAL)
        output.elapsed_ms = (perf_counter() - start) * 1000
        output.model_version = self.version
        output.extra["roi_coverage"] = roi_coverage
        return output

    def _inspect(
        self, image: np.ndarray, context: InspectionContext, roi_coverage: dict[str, float]
    ) -> InspectorOutput:
        validate_image(image)
        height, width = image.shape[:2]
        expected_wh = tuple(
            actual if expected is None else expected
            for expected, actual in zip(self._expected_wh, (width, height), strict=True)
        )
        if expected_wh != (width, height):
            raise ImageInvalidError(
                f"Image size {(width, height)} differs from recipe size {expected_wh}",
                code=ErrorCode.IMAGE_SIZE_MISMATCH,
            )
        golden = self._library.get(context.fov_id)
        result = align(image, golden, self._alignment, ecc_refine=self._ecc_refine)
        warped_gray = gaussian_denoise(to_gray(result.warped))
        golden_gray = gaussian_denoise(to_gray(golden))
        signed = cv2.subtract(warped_gray, golden_gray, dtype=cv2.CV_16S)
        diff = cv2.absdiff(warped_gray, golden_gray)
        mean_ssim, similarity = ssim(warped_gray, golden_gray)
        footprint = None
        valid = None
        coverage_masks: dict[int, np.ndarray] = {}
        if self._alignment != "none":
            coverage = cv2.warpPerspective(
                np.full((height, width), 255, np.uint8), result.homography, (width, height)
            )
            footprint = cv2.compare(coverage, 255, cv2.CMP_EQ)
            # The diff and SSIM windows must not sample padding introduced by registration.
            valid = _erode_coverage(footprint, SSIM_FOOTPRINT_RADIUS)
            coverage_masks[SSIM_FOOTPRINT_RADIUS] = valid
            if not cv2.countNonZero(valid):
                raise AlignmentError("No usable overlapping pixels after registration")
            mean_ssim = cv2.mean(similarity, valid)[0]

        inverse = np.linalg.inv(result.homography) if valid is not None else None
        defects = []
        differences: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rois = self._rois or [self._defaults.model_copy(update={"w": width, "h": height})]
        for roi in rois:
            if not roi.enabled:
                continue
            if roi.x + roi.w > width or roi.y + roi.h > height:
                raise RecipeError(f"ROI {roi.name!r} exceeds the golden image bounds")
            region = np.s_[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            tolerance = roi.edge_tolerance_px
            roi_valid = None
            covered = 1.0
            if footprint is not None:
                radius = max(SSIM_FOOTPRINT_RADIUS, tolerance + 1)
                if radius not in coverage_masks:
                    coverage_masks[radius] = _erode_coverage(footprint, radius)
                roi_valid = coverage_masks[radius][region]
                covered = cv2.countNonZero(roi_valid) / (roi.w * roi.h)
            roi_coverage[roi.name] = covered
            if self._rois and covered < MIN_ROI_COVERAGE:
                raise AlignmentError(
                    f"ROI {roi.name!r} has {covered:.1%} usable coverage, below {MIN_ROI_COVERAGE:.0%}"
                )
            if tolerance not in differences:
                kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
                differences[tolerance] = (
                    cv2.subtract(warped_gray, cv2.dilate(golden_gray, kernel)),
                    cv2.subtract(cv2.erode(golden_gray, kernel), warped_gray),
                )
            extra, missing = differences[tolerance]
            defects.extend(
                self._find_defects(
                    roi, signed[region], similarity[region], roi_valid, extra[region], missing[region]
                )
            )

        anomaly_map = diff.astype(np.float32) / 255
        if inverse is not None:
            for defect in defects:
                x1, y1, x2, y2 = map_bbox_to_image(defect.bbox, result.homography).xyxy
                left, top = max(0, x1), max(0, y1)
                defect.bbox = BBox(left, top, min(width, x2) - left, min(height, y2) - top)
            anomaly_map[valid == 0] = 0
            anomaly_map = cv2.warpPerspective(anomaly_map, inverse, (width, height))
        return InspectorOutput(
            self.name,
            ok=True,
            defects=defects,
            anomaly_map=anomaly_map,
            extra={
                "alignment": {
                    "method": result.method,
                    "homography": result.homography.tolist(),
                    "inliers": result.inliers,
                    "inlier_ratio": result.inlier_ratio,
                    "reproj_error_px": result.reproj_error_px,
                    "elapsed_ms": result.elapsed_ms,
                    "coverage": cv2.countNonZero(valid) / (width * height) if valid is not None else 1.0,
                },
                "ssim": mean_ssim,
            },
        )

    def _find_defects(
        self,
        roi: ROI,
        signed: np.ndarray,
        similarity: np.ndarray,
        valid: np.ndarray | None,
        extra: np.ndarray,
        missing: np.ndarray,
    ) -> list[Defect]:
        evidence = similarity < roi.ssim_threshold
        if valid is not None:
            evidence &= valid != 0
        findings = []
        for excess, defect_type in ((extra, "extra_material"), (missing, "missing_material")):
            support = (evidence & (excess >= roi.diff_threshold)).astype(np.uint8)
            mask = support
            if self._kernel.size > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
            if valid is not None:
                mask[valid == 0] = 0
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < roi.min_defect_area_px:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                local = np.zeros((h, w), np.uint8)
                cv2.drawContours(local, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
                region = np.s_[y : y + h, x : x + w]
                local = cv2.bitwise_and(cv2.bitwise_and(local, mask[region]), support[region])
                mean_signed = cv2.mean(signed[region], local)[0]
                mean_ssim = cv2.mean(similarity[region], local)[0]
                mean_excess = cv2.mean(excess[region], local)[0]
                confidence = min(1.0, (mean_excess / 255 + 1 - mean_ssim) / 2)
                findings.append(
                    Defect(
                        defect_type=defect_type,
                        confidence=confidence,
                        bbox=BBox(roi.x + x, roi.y + y, w, h),
                        source=DefectSource.GOLDEN,
                        roi_name=roi.name if self._rois else None,
                        area_px=round(area),
                        extra={
                            "mean_abs_diff": abs(mean_signed),
                            "mean_signed_diff": mean_signed,
                            "mean_tolerance_diff": mean_excess,
                            "ssim": mean_ssim,
                        },
                    )
                )
        return findings


def _erode_coverage(footprint: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    return cv2.erode(footprint, np.ones((size, size), np.uint8))
