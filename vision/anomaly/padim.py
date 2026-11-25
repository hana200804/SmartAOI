"""PaDiM with streaming per-position covariance and Mahalanobis scoring."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import isfinite

import numpy as np
import torch
from torch import Tensor, nn

from vision.anomaly.backbone import FeatureBackbone, Prediction, batches, prediction_maps


class PaDiM(nn.Module):
    def __init__(
        self,
        backbone: FeatureBackbone,
        d: int = 100,
        image_size: int = 256,
        *,
        epsilon: float = 0.01,
        batch_size: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if image_size < 16 or not 1 <= d <= backbone.channels:
            raise ValueError("PaDiM requires image_size >= 16 and a valid feature subset size")
        if not isfinite(epsilon) or epsilon <= 0 or batch_size < 1:
            raise ValueError("PaDiM epsilon and batch_size must be positive")
        self.backbone = backbone
        self.image_size = image_size
        self.d = d
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.seed = seed
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(backbone.channels, generator=generator)[:d].to(backbone.device)
        self.register_buffer("indices", indices)
        self.register_buffer("mean", None)
        self.register_buffer("precision", None)

    def _features(self, images: Sequence[np.ndarray]) -> Tensor:
        return self.backbone(images, self.image_size, aggregate=False).index_select(1, self.indices)

    @torch.inference_mode()
    def fit(self, images: Iterable[np.ndarray]) -> None:
        count = 0
        mean = scatter = None
        for batch in batches(images, self.batch_size):
            features = self._features(batch).flatten(2).permute(2, 0, 1)
            batch_mean = features.mean(dim=1)
            centered = features - batch_mean[:, None, :]
            batch_scatter = centered.transpose(1, 2) @ centered
            if mean is None:
                mean, scatter = batch_mean, batch_scatter
            else:
                # Merge centered sums to avoid cancellation when variance is small.
                delta = batch_mean - mean
                scatter += batch_scatter + delta[:, :, None] * delta[:, None, :] * (
                    count * len(batch) / (count + len(batch))
                )
                mean += delta * (len(batch) / (count + len(batch)))
            count += len(batch)
        if count < 2 or mean is None or scatter is None:
            raise ValueError("PaDiM requires at least two training images")
        covariance = scatter / (count - 1)
        covariance.diagonal(dim1=-2, dim2=-1).add_(self.epsilon)
        precision = torch.cholesky_inverse(torch.linalg.cholesky(covariance))
        self.mean, self.precision = mean, precision

    def predict(self, image: np.ndarray) -> Prediction:
        return self.predict_batch([image])[0]

    @torch.inference_mode()
    def predict_batch(self, images: Sequence[np.ndarray]) -> list[Prediction]:
        if self.mean is None or self.precision is None:
            raise RuntimeError("PaDiM has no fitted Gaussian parameters")
        if not len(images):
            return []
        features = self._features(images)
        batch, _, height, width = features.shape
        delta = features.flatten(2).permute(2, 0, 1) - self.mean[:, None, :]
        distance = ((delta @ self.precision) * delta).sum(dim=-1).clamp_min_(0).sqrt_()
        return prediction_maps(distance.T.reshape(batch, height, width), images, self.image_size)
