"""Ultralytics YOLOv8/11 raw-head inference without PyTorch."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from core.errors import InferenceError, ModelNotFoundError
from core.models import BBox
from vision.detection.classes import DEEPPCB_CLASSES
from vision.preprocessing.image_io import validate_image


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    def restore(self, boxes: np.ndarray) -> np.ndarray:
        coords = boxes.astype(np.float64, copy=True)
        coords[:, 0::2] = (coords[:, 0::2] - self.left) * (self.width / self.resized_width)
        coords[:, 1::2] = (coords[:, 1::2] - self.top) * (self.height / self.resized_height)
        coords[:, 0::2] = coords[:, 0::2].clip(0, self.width)
        coords[:, 1::2] = coords[:, 1::2].clip(0, self.height)
        return np.rint(coords).astype(int)


class Detector(Protocol):
    iou: float

    def predict(self, image: np.ndarray) -> list[Detection]: ...


class RawYoloDetector(Detector, Protocol):
    model_path: Path
    imgsz: int
    names: tuple[str, ...]
    conf: float
    input_mode: str
    backend: str
    device: str

    def infer(self, tensor: np.ndarray) -> np.ndarray: ...

    def predict(self, image: np.ndarray) -> list[Detection]:
        tensor, transform = letterbox(image, self.imgsz)
        return decode_yolo(self.infer(tensor), transform, self.names, self.conf, self.iou)


def letterbox(image: np.ndarray, imgsz: int) -> tuple[np.ndarray, Letterbox]:
    """Return a static RGB NCHW FP32 tensor and the inverse coordinate transform."""
    validate_image(image)
    if imgsz <= 0:
        raise ValueError("Image input size must be positive")
    height, width = image.shape[:2]
    ratio = min(imgsz / width, imgsz / height)
    new_width, new_height = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (imgsz - new_width) // 2, (imgsz - new_height) // 2
    scaled = (
        image if (new_width, new_height) == (width, height) else cv2.resize(image, (new_width, new_height))
    )
    padded = cv2.copyMakeBorder(
        scaled,
        top,
        imgsz - new_height - top,
        left,
        imgsz - new_width - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255
    return tensor, Letterbox(width, height, new_width, new_height, left, top)


def class_nms(detections: list[Detection], iou: float) -> list[Detection]:
    by_class: dict[int, list[Detection]] = {}
    for detection in detections:
        by_class.setdefault(detection.class_id, []).append(detection)
    kept = []
    for members in by_class.values():
        boxes = [(d.bbox.x, d.bbox.y, d.bbox.w, d.bbox.h) for d in members]
        indices = cv2.dnn.NMSBoxes(boxes, [d.confidence for d in members], 0.0, iou)
        kept.extend(members[int(index)] for index in np.asarray(indices).ravel())
    return sorted(kept, key=lambda detection: -detection.confidence)


def decode_yolo(
    raw: np.ndarray, transform: Letterbox, names: tuple[str, ...], conf: float, iou: float
) -> list[Detection]:
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 5 or not raw.shape[2]:
        raise InferenceError(f"Expected raw YOLO output (1, 4+nc, N), received {raw.shape}")
    if not np.isfinite(raw).all() or np.min(raw[:, 2:]) < 0 or np.max(raw[:, 4:]) > 1:
        raise InferenceError("Raw YOLO output contains invalid coordinates or scores")
    nc = raw.shape[1] - 4
    if not names:
        names = DEEPPCB_CLASSES if nc == len(DEEPPCB_CLASSES) else tuple(str(i) for i in range(nc))
    if nc != len(names):
        raise InferenceError(f"Model has {nc} scores per box and {len(names)} class names")
    rows = raw[0].T
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), classes + 4]
    accepted = np.flatnonzero((scores >= conf) & (scores > 0))
    selected = rows[accepted, :4]
    centers, half_sides = selected[:, :2], selected[:, 2:] / 2
    coords = transform.restore(np.concatenate((centers - half_sides, centers + half_sides), axis=1))
    detections = [
        Detection(
            int(classes[index]), names[classes[index]], float(scores[index]), BBox(x, y, x2 - x, y2 - y)
        )
        for index, (x, y, x2, y2) in zip(accepted, coords.tolist(), strict=True)
        if x2 > x and y2 > y
    ]
    return class_nms(detections, iou)


def parse_names(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    names = ast.literal_eval(value)
    if isinstance(names, dict):
        mapping = {int(key): name for key, name in names.items()}
        if sorted(mapping) != list(range(len(mapping))):
            raise ValueError("YOLO class IDs must be consecutive from zero")
        names = [mapping[i] for i in range(len(mapping))]
    if (
        not isinstance(names, (list, tuple))
        or not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid YOLO class names metadata")
    return tuple(names)


class YoloOnnxDetector(RawYoloDetector):
    backend = "onnxruntime"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int | None = 640,
        conf: float = 0.25,
        iou: float = 0.5,
        providers: list[str] | None = None,
        *,
        threads: int = 2,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelNotFoundError(f"Missing ONNX model: {self.model_path}")
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("Confidence and NMS IoU must be in [0, 1]")
        if providers is None:
            providers = ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        if not providers or any(provider not in available for provider in providers):
            raise ValueError(f"Unsupported ONNX Runtime providers: {providers}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=providers)
        provider = self.session.get_providers()[0]
        if provider == "CUDAExecutionProvider":
            device_id = self.session.get_provider_options()[provider].get("device_id", "0")
            self.device = f"cuda:{device_id}"
        else:
            self.device = "cpu" if provider == "CPUExecutionProvider" else provider
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise InferenceError("Expected one ONNX input and one raw detection output")
        shape = inputs[0].shape
        if imgsz is None and len(shape) == 4 and isinstance(shape[2], int):
            imgsz = shape[2]
        if imgsz is None or imgsz <= 0 or shape != [1, 3, imgsz, imgsz] or inputs[0].type != "tensor(float)":
            raise InferenceError(f"Expected static FP32 input (1, 3, {imgsz}, {imgsz}), received {shape}")
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = parse_names(metadata.get("names"))
        self.input_mode = metadata.get("smartaoi_input_mode", "test")
        if self.input_mode not in ("test", "composite"):
            raise InferenceError(f"Unsupported detector input mode: {self.input_mode!r}")

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: tensor})[0]
