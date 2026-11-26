"""DeepPCB class order and reference-guided input encoding."""

import cv2
import numpy as np

from vision.preprocessing.image_io import validate_image

DEEPPCB_CLASSES = ("open", "short", "mousebite", "spur", "spurious_copper", "pin_hole")


def make_composite(image: np.ndarray, golden: np.ndarray) -> np.ndarray:
    """Encode test, golden and absolute difference as B, G and R."""
    validate_image(image)
    validate_image(golden, (image.shape[1], image.shape[0]))
    test = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    template = cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY)
    return cv2.merge((test, template, cv2.absdiff(test, template)))
