"""Image and coordinate handling shared by the label readers."""

import numpy as np

from core.errors import ImageInvalidError
from core.models import BBox

Polygon = tuple[tuple[float, float], ...]


def crop_image(image: np.ndarray, roi: BBox | None) -> np.ndarray:
    """Validate a uint8 grayscale or BGR image and crop a fully contained ROI."""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or not image.size
        or (image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3))
    ):
        raise ImageInvalidError("OCR requires a nonempty uint8 grayscale or BGR image")
    if roi is None:
        return image
    x1, y1, x2, y2 = roi.xyxy
    height, width = image.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ImageInvalidError("OCR ROI exceeds image bounds")
    return image[y1:y2, x1:x2]


def polygon(points: np.ndarray) -> Polygon:
    return tuple((float(x), float(y)) for x, y in points)
