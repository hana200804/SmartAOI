"""Frozen torchvision features shared by the anomaly models."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import Literal, TypeVar

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, Wide_ResNet50_2_Weights, resnet18, wide_resnet50_2

from core.errors import ImageInvalidError

BackboneName = Literal["resnet18", "wide_resnet50_2"]
Prediction = tuple[float, np.ndarray]
CHANNELS = {"resnet18": 384, "wide_resnet50_2": 1536}
T = TypeVar("T")


def batches(items: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    """Consume an iterable in bounded batches, including its final partial batch."""
    iterator = iter(items)
    while batch := tuple(islice(iterator, size)):
        yield batch


def resolve_device(device: str | torch.device) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def validate_image(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ImageInvalidError("Expected a non-empty HxWx3 BGR uint8 image")


class FeatureBackbone(nn.Module):
    """Extract ImageNet-normalized layer2 and layer3 features on the layer2 grid."""

    def __init__(
        self,
        name: BackboneName = "resnet18",
        *,
        weights: Literal["DEFAULT"] | None = "DEFAULT",
        device: str | torch.device = "auto",
        amp: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.amp = amp
        if name == "resnet18":
            selected = ResNet18_Weights.DEFAULT if weights == "DEFAULT" else None
            resnet = resnet18(weights=selected)
        elif name == "wide_resnet50_2":
            selected = Wide_ResNet50_2_Weights.DEFAULT if weights == "DEFAULT" else None
            resnet = wide_resnet50_2(weights=selected)
        else:
            raise ValueError(f"Unsupported feature backbone: {name}")
        self.weights_name = selected.name if selected is not None else None
        self.channels = CHANNELS[name]
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1)
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False).eval().to(resolve_device(device))

    @property
    def device(self) -> torch.device:
        return self.mean.device

    @torch.inference_mode()
    def forward(self, images: Sequence[np.ndarray], image_size: int, *, aggregate: bool = True) -> Tensor:
        resized = []
        for image in images:
            validate_image(image)
            interpolation = cv2.INTER_AREA if min(image.shape[:2]) >= image_size else cv2.INTER_LINEAR
            resized.append(
                cv2.resize(image, (image_size, image_size), interpolation=interpolation)[:, :, ::-1]
            )
        batch = torch.from_numpy(np.stack(resized)).to(self.device).permute(0, 3, 1, 2).float()
        batch = (batch / 255 - self.mean) / self.std
        self.eval()
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.amp and self.device.type == "cuda"
        ):
            layer2 = self.layer2(self.stem(batch))
            layer3 = self.layer3(layer2)
            if aggregate:
                layer2 = F.avg_pool2d(layer2, 3, stride=1, padding=1)
                layer3 = F.avg_pool2d(layer3, 3, stride=1, padding=1)
            layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((layer2, layer3), dim=1).float()


def prediction_maps(scores: Tensor, images: Sequence[np.ndarray], image_size: int) -> list[Prediction]:
    raw_maps = scores.cpu().numpy()
    predictions = []
    for raw_map, image in zip(raw_maps, images, strict=True):
        resized = cv2.resize(raw_map, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        smoothed = cv2.GaussianBlur(resized, (0, 0), sigmaX=4)
        height, width = image.shape[:2]
        anomaly_map = cv2.resize(smoothed, (width, height), interpolation=cv2.INTER_LINEAR)
        predictions.append((float(raw_map.max()), anomaly_map))
    return predictions
