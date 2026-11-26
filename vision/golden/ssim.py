"""Single-scale structural similarity with the Gaussian window from Wang et al."""

import cv2
import numpy as np

from core.errors import ImageInvalidError
from vision.preprocessing.filters import to_gray
from vision.preprocessing.image_io import validate_image


def _gray_float(image: np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray) and image.ndim == 2:
        if image.dtype != np.uint8 or not image.size:
            raise ImageInvalidError("Expected a nonempty uint8 grayscale image")
    else:
        validate_image(image)
        image = to_gray(image)
    return image.astype(np.float32)


def ssim(image: np.ndarray, golden: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the mean SSIM and a float32 map in [-1, 1] for gray or BGR uint8 inputs."""
    x, y = _gray_float(image), _gray_float(golden)
    if x.shape != y.shape:
        raise ImageInvalidError("SSIM inputs must have the same size")
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x_sq, mu_y_sq, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    var_x = cv2.GaussianBlur(x**2, (11, 11), 1.5) - mu_x_sq
    var_y = cv2.GaussianBlur(y**2, (11, 11), 1.5) - mu_y_sq
    cov_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    result = (2 * mu_xy + c1) * (2 * cov_xy + c2) / ((mu_x_sq + mu_y_sq + c1) * (var_x + var_y + c2))
    np.clip(result, -1, 1, out=result)
    return float(result.mean()), result
