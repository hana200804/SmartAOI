"""PatchCore with a bounded, projected greedy coreset and exact k-NN scoring."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from vision.anomaly.backbone import FeatureBackbone, Prediction, batches, prediction_maps


class PatchCore(nn.Module):
    def __init__(
        self,
        backbone: FeatureBackbone,
        image_size: int = 256,
        coreset_ratio: float = 0.1,
        k: int = 1,
        *,
        candidate_limit: int = 8192,
        batch_size: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if image_size < 16 or not 0 < coreset_ratio <= 1 or k not in (1, 3):
            raise ValueError("PatchCore requires image_size >= 16, coreset_ratio in (0, 1], and k of 1 or 3")
        if candidate_limit < k or batch_size < 1:
            raise ValueError("PatchCore candidate_limit must cover k and batch_size must be positive")
        self.backbone = backbone
        self.image_size = image_size
        self.coreset_ratio = coreset_ratio
        self.k = k
        self.candidate_limit = candidate_limit
        self.batch_size = batch_size
        self.seed = seed
        self.register_buffer("memory_bank", None)

    @torch.inference_mode()
    def fit(self, images: Iterable[np.ndarray]) -> None:
        generator = torch.Generator().manual_seed(self.seed)
        candidates = priorities = None
        for batch in batches(images, self.batch_size):
            patches = (
                self.backbone(batch, self.image_size).permute(0, 2, 3, 1).reshape(-1, self.backbone.channels)
            )
            keys = torch.rand(len(patches), generator=generator, dtype=torch.float64).to(patches.device)
            if candidates is not None:
                keys = torch.cat((priorities, keys))
                patches = torch.cat((candidates, patches))
            # shortcut: Greedy search covers a uniform reservoir, increase the cap if rare patterns are missed.
            priorities, indices = keys.topk(min(self.candidate_limit, len(keys)), sorted=False)
            candidates = patches[indices]
        if candidates is None:
            raise ValueError("PatchCore requires training images")
        target = min(len(candidates), max(self.k, math.ceil(self.coreset_ratio * len(candidates))))
        if target < self.k:
            raise ValueError("PatchCore training produced fewer patches than k")
        if target == len(candidates):
            self.memory_bank = candidates.contiguous()
            return

        width = min(64, candidates.shape[1])
        projection = torch.randn(candidates.shape[1], width, generator=generator).to(candidates.device)
        projected = candidates @ (projection / math.sqrt(width))
        chunks = projected.split(4096)
        nearest = [torch.full((len(chunk),), torch.inf, device=projected.device) for chunk in chunks]
        selected = torch.empty(target, dtype=torch.long, device=projected.device)
        index = (projected - projected.mean(dim=0)).square().sum(dim=1).argmax().reshape(1)
        for step in range(target):
            selected[step : step + 1] = index
            center = projected.index_select(0, index)
            for i, chunk in enumerate(chunks):
                nearest[i] = torch.minimum(nearest[i], (chunk - center).square().sum(dim=1))
            minimum_distances = torch.cat(nearest)
            minimum_distances.scatter_(0, selected[: step + 1], -torch.inf)
            index = minimum_distances.argmax().reshape(1)
        self.memory_bank = candidates[selected].contiguous()

    def predict(self, image: np.ndarray) -> Prediction:
        return self.predict_batch([image])[0]

    @torch.inference_mode()
    def predict_batch(self, images: Sequence[np.ndarray]) -> list[Prediction]:
        if self.memory_bank is None:
            raise RuntimeError("PatchCore has no fitted memory bank")
        if not len(images):
            return []
        features = self.backbone(images, self.image_size)
        batch, channels, height, width = features.shape
        patches = features.permute(0, 2, 3, 1).reshape(-1, channels)
        scores = []
        for query in patches.split(1024):
            nearest = torch.full((len(query), self.k), torch.inf, device=query.device)
            for bank in self.memory_bank.split(4096):
                distances = torch.cdist(query, bank)
                if self.k == 1:
                    nearest = torch.minimum(nearest, distances.amin(dim=1, keepdim=True))
                else:
                    local = distances.topk(min(self.k, len(bank)), largest=False).values
                    nearest = torch.cat((nearest, local), dim=1).topk(self.k, largest=False).values
            scores.append(nearest.mean(dim=1))
        return prediction_maps(torch.cat(scores).reshape(batch, height, width), images, self.image_size)
