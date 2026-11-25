"""PyTorch raw-head comparison for offline evaluation and benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision.detection.yolo_onnx import Detection, decode_yolo, letterbox


class TorchComparisonDetector:
    def __init__(
        self,
        checkpoint: Path,
        imgsz: int,
        conf: float,
        iou: float,
        device: str,
        threads: int,
        *,
        half: bool = False,
    ) -> None:
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device(f"cuda:{device}" if device.isdecimal() else device)
        self.dtype = torch.float16 if half else torch.float32
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.model = (
            YOLO(checkpoint).model.fuse(verbose=False).to(device=self.device, dtype=self.dtype).eval()
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.names = tuple(self.model.names[index] for index in range(len(self.model.names)))

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            inputs = self.torch.from_numpy(tensor).to(device=self.device, dtype=self.dtype)
            return self.model(inputs)[0].float().cpu().numpy()

    def predict(self, image: np.ndarray) -> list[Detection]:
        tensor, transform = letterbox(image, self.imgsz)
        return decode_yolo(self.infer(tensor), transform, self.names, self.conf, self.iou)
