"""Grayscale conversion and denoising for inspection."""

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_denoise(gray: np.ndarray) -> np.ndarray:
    """Suppress pixel-scale sensor and compression noise."""
    return cv2.GaussianBlur(gray, (3, 3), 0)
