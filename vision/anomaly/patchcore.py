"""PatchCore with a bounded, projected greedy coreset and exact k-NN scoring."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from vision.anomaly.backbone import FeatureBackbone, Prediction, batches, prediction_maps

DEFAULT_CANDIDATE_LIMIT = 262144
DEFAULT_CORESET_RATIO = 8384 / DEFAULT_CANDIDATE_LIMIT


def _greedy_indices(projected: Tensor, target: int) -> Tensor:
    """Select projected farthest-first centers with bounded distance workspaces."""
    norms = projected.square().sum(dim=1)
    nearest = torch.full_like(norms, torch.inf)
    selected = torch.empty(target, dtype=torch.long, device=projected.device)
    index = (projected - projected.mean(dim=0)).square().sum(dim=1).argmax().reshape(1)
    chunks = tuple(zip(projected.split(65536), norms.split(65536), nearest.split(65536), strict=True))
    for step in range(target):
        selected[step : step + 1] = index
        center = projected.index_select(0, index).flatten()
        center_norm = norms.index_select(0, index)
        for features, norm, best in chunks:
            distance = torch.addmv(norm, features, center, alpha=-2).add_(center_norm).clamp_min_(0)
            torch.minimum(best, distance, out=best)
        nearest.index_fill_(0, index, -torch.inf)
        index = nearest.argmax().reshape(1)
    return selected


class PatchCore(nn.Module):
    """Search a uniform candidate reservoir capped by `candidate_limit`.

    `coreset_ratio` is the fraction of that reservoir retained after projected
    farthest-first selection. Larger caps pass more sampled patches to the
    greedy selection and use more memory during fitting.
    """

    def __init__(
        self,
        backbone: FeatureBackbone,
        image_size: int = 256,
        coreset_ratio: float = DEFAULT_CORESET_RATIO,
        k: int = 1,
        *,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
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
        storage = active_slots = priorities = None
        for batch in batches(images, self.batch_size):
            patches = (
                self.backbone(batch, self.image_size).permute(0, 2, 3, 1).reshape(-1, self.backbone.channels)
            )
            keys = torch.rand(len(patches), generator=generator, dtype=torch.float64).to(patches.device)
            if storage is None:
                storage = patches.new_empty((self.candidate_limit, patches.shape[1]))
                active_slots = torch.empty(0, device=patches.device, dtype=torch.long)
            if priorities is not None:
                keys = torch.cat((priorities, keys))
            priorities, indices = keys.topk(min(self.candidate_limit, len(keys)), sorted=False)
            # Keep previous winners in place and fill only slots vacated by the top-k update.
            is_old = indices < len(active_slots)
            next_slots = torch.empty_like(indices)
            kept_slots = active_slots[indices[is_old]]
            next_slots[is_old] = kept_slots
            free_slots = torch.ones(self.candidate_limit, device=patches.device, dtype=torch.bool)
            free_slots[kept_slots] = False
            new_indices = indices[~is_old] - len(active_slots)
            inserted_slots = free_slots.nonzero().flatten()[: len(new_indices)]
            storage[inserted_slots] = patches[new_indices]
            next_slots[~is_old] = inserted_slots
            active_slots = next_slots
        if storage is None or active_slots is None:
            raise ValueError("PatchCore requires training images")
        target = min(len(active_slots), max(self.k, math.ceil(self.coreset_ratio * len(active_slots))))
        if target < self.k:
            raise ValueError("PatchCore training produced fewer patches than k")
        if target == len(active_slots):
            self.memory_bank = storage.index_select(0, active_slots)
            return

        width = min(64, storage.shape[1])
        projection = torch.randn(storage.shape[1], width, generator=generator).to(storage.device)
        projection /= math.sqrt(width)
        projected = storage.new_empty((len(active_slots), width))
        for destination, slots in zip(projected.split(4096), active_slots.split(4096), strict=True):
            torch.mm(storage.index_select(0, slots), projection, out=destination)
        selected = _greedy_indices(projected, target)
        self.memory_bank = storage.index_select(0, active_slots[selected])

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
