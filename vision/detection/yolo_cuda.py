"""Run local Ultralytics detection checkpoints on CUDA in FP32."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np

from core.errors import InferenceError, ModelNotFoundError
from vision.detection.yolo_onnx import RawYoloDetector, parse_names


def cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


class YoloCudaDetector(RawYoloDetector):
    backend = "pytorch"
    device = "cuda:0"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.5,
        *,
        input_mode: str = "test",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelNotFoundError(f"Missing PyTorch model: {self.model_path}")
        if self.model_path.suffix != ".pt":
            raise InferenceError(f"Expected a .pt checkpoint: {self.model_path}")
        if imgsz <= 0 or not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("Expected a positive image size and confidence and NMS IoU in [0, 1]")
        if input_mode not in ("test", "composite"):
            raise InferenceError(f"Unsupported detector input mode: {input_mode!r}")

        import torch
        from ultralytics import YOLO

        checkpoint = YOLO(self.model_path, task="detect")
        model = checkpoint.model
        if checkpoint.task != "detect" or getattr(model, "end2end", False):
            raise InferenceError("Expected a YOLO detector with a raw detection head")
        self.names = parse_names(repr(model.names))
        self.imgsz, self.conf, self.iou, self.input_mode = imgsz, conf, iou, input_mode
        self._torch = torch
        self._model = model.fuse(verbose=False).to(device=self.device, dtype=torch.float32).eval()
        self._lock = Lock()

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        # The detection head caches anchors on the first forward pass.
        with self._lock, self._torch.inference_mode():
            inputs = self._torch.from_numpy(tensor).to(device=self.device, dtype=self._torch.float32)
            raw = self._model(inputs)
            if isinstance(raw, tuple):
                raw = raw[0]
            if not isinstance(raw, self._torch.Tensor):
                raise InferenceError("Expected a raw YOLO detection tensor")
            return raw.cpu().numpy()
