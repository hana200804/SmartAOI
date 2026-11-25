"""Read, validate and write OpenCV images on Unicode paths."""

from pathlib import Path

import cv2
import numpy as np

from core.errors import ErrorCode, ImageInvalidError


def validate_image(img: np.ndarray | None, expected_wh: tuple[int, int] | None = None) -> None:
    """Require a nonempty BGR uint8 image and, optionally, a specific size."""
    if (
        not isinstance(img, np.ndarray)
        or img.dtype != np.uint8
        or img.ndim != 3
        or img.shape[2] != 3
        or not img.size
    ):
        raise ImageInvalidError("Expected a nonempty H×W×3 BGR uint8 image")
    actual_wh = (img.shape[1], img.shape[0])
    if expected_wh is not None and actual_wh != expected_wh:
        raise ImageInvalidError(
            f"Image size {actual_wh} differs from expected {expected_wh}", code=ErrorCode.IMAGE_SIZE_MISMATCH
        )


def load_image(path: str | Path) -> np.ndarray:
    """Decode an image as BGR uint8, including grayscale inputs."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, ValueError, cv2.error) as exc:
        raise ImageInvalidError(f"Cannot read image {path}: {exc}") from exc
    if img is None:
        raise ImageInvalidError(f"Cannot decode image {path}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    """Encode a BGR uint8 image using the filename extension."""
    validate_image(img)
    try:
        ok, encoded = cv2.imencode(Path(path).suffix, img)
        if not ok:
            raise ImageInvalidError(f"Cannot encode image {path}")
        encoded.tofile(path)
    except (OSError, ValueError, cv2.error) as exc:
        raise ImageInvalidError(f"Cannot write image {path}: {exc}") from exc
