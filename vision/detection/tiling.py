"""Run detection on overlapping tiles and suppress duplicate global boxes."""

from dataclasses import replace

import numpy as np

from core.models import BBox
from vision.detection.yolo_onnx import Detection, Detector, class_nms
from vision.preprocessing.image_io import validate_image


def _starts(length: int, tile: int, stride: int) -> list[int]:
    end = max(0, length - tile)
    return [*range(0, end, stride), end]


def predict_tiled(detector: Detector, image: np.ndarray, tile: int, overlap: float = 0.25) -> list[Detection]:
    validate_image(image)
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError("Tile must be positive and overlap must be in [0, 1)")
    height, width = image.shape[:2]
    if tile >= max(width, height):
        return detector.predict(image)
    stride = max(1, int(tile * (1 - overlap)))
    detections = []
    for y in _starts(height, tile, stride):
        for x in _starts(width, tile, stride):
            for detection in detector.predict(image[y : y + tile, x : x + tile]):
                box = detection.bbox
                detections.append(replace(detection, bbox=BBox(box.x + x, box.y + y, box.w, box.h)))
    return class_nms(detections, detector.iou)
