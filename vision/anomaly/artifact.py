"""Self-contained, tensor-only versioned artifact persistence."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from math import ceil, isfinite
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from core.errors import InferenceError, ModelNotFoundError
from vision.anomaly.backbone import FeatureBackbone, resolve_device
from vision.anomaly.calibration import NormalScoreCalibration
from vision.anomaly.padim import PaDiM
from vision.anomaly.patchcore import PatchCore

AnomalyModel = PatchCore | PaDiM
ARTIFACT_VERSION = "1.0.0"


@dataclass(frozen=True)
class LoadedAnomalyArtifact:
    model: AnomalyModel
    threshold: float
    version: str
    calibration: NormalScoreCalibration | None
    train_info: dict[str, Any]


def save_artifact(
    path: str | Path,
    model: AnomalyModel,
    *,
    threshold: float,
    normalization_stats: dict[str, float],
    train_info: dict[str, Any],
    calibration: NormalScoreCalibration | None = None,
) -> Path:
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError("Artifact threshold must be positive and finite")
    if calibration is not None and threshold != calibration.review_raw:
        raise ValueError("Artifact threshold must match the normal calibration anchor")
    if isinstance(model, PatchCore):
        method = "patchcore"
        settings = {
            "coreset_ratio": model.coreset_ratio,
            "k": model.k,
            "candidate_limit": model.candidate_limit,
        }
        learned = {"memory_bank": model.memory_bank}
    else:
        method = "padim"
        settings = {"d": model.d, "epsilon": model.epsilon}
        learned = {"indices": model.indices, "mean": model.mean, "precision": model.precision}
    if any(tensor is None for tensor in learned.values()):
        raise ValueError("Cannot save an unfitted anomaly model")

    payload = {
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "method": method,
        "backbone": model.backbone.name,
        "weights": model.backbone.weights_name,
        "amp": model.backbone.amp,
        "image_size": model.image_size,
        "settings": {**settings, "seed": model.seed, "batch_size": model.batch_size},
        "backbone_state": {key: value.cpu() for key, value in model.backbone.state_dict().items()},
        "learned": {key: value.cpu() for key, value in learned.items()},
        "threshold": threshold,
        "normalization_stats": normalization_stats,
        "train_info": train_info,
    }
    if calibration is not None:
        payload["normal_score_calibration_v1"] = asdict(calibration)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
    return destination


def _restore(payload: dict[str, Any]) -> AnomalyModel:
    if payload["version"] != ARTIFACT_VERSION:
        raise ValueError(f"Unsupported anomaly artifact version: {payload['version']}")
    backbone = FeatureBackbone(payload["backbone"], weights=None, device="cpu", amp=payload["amp"])
    backbone.load_state_dict(payload["backbone_state"])
    backbone.weights_name = payload["weights"]
    image_size, learned = payload["image_size"], payload["learned"]
    if payload["method"] == "patchcore":
        model = PatchCore(backbone, image_size=image_size, **payload["settings"])
        bank = learned["memory_bank"]
        if (
            not isinstance(bank, Tensor)
            or bank.ndim != 2
            or bank.shape[1] != backbone.channels
            or not model.k <= len(bank) <= model.candidate_limit
            or bank.dtype != torch.float32
            or not torch.isfinite(bank).all()
        ):
            raise ValueError("Invalid PatchCore memory bank")
        model.memory_bank = bank
        return model
    if payload["method"] != "padim":
        raise ValueError(f"Unknown artifact method: {payload['method']}")
    model = PaDiM(backbone, image_size=image_size, **payload["settings"])
    positions = ceil(image_size / 8) ** 2
    d = model.d
    indices, mean, precision = (learned[key] for key in ("indices", "mean", "precision"))
    if (
        not isinstance(indices, Tensor)
        or indices.shape != (d,)
        or indices.dtype != torch.long
        or len(indices.unique()) != d
        or indices.min() < 0
        or indices.max() >= backbone.channels
        or not isinstance(mean, Tensor)
        or not isinstance(precision, Tensor)
        or mean.shape != (positions, d)
        or precision.shape != (positions, d, d)
        or mean.dtype != torch.float32
        or precision.dtype != torch.float32
        or not torch.isfinite(mean).all()
        or not torch.isfinite(precision).all()
    ):
        raise ValueError("Invalid PaDiM Gaussian parameters")
    model.indices, model.mean, model.precision = indices, mean, precision
    return model


def read_artifact(path: str | Path, device: str | torch.device = "auto") -> LoadedAnomalyArtifact:
    """Load model state and optional normal-only operating-point calibration."""
    try:
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        threshold = float(payload["threshold"])
        if not isfinite(threshold) or threshold <= 0:
            raise ValueError("Invalid anomaly calibration threshold")
        calibration = (
            NormalScoreCalibration(**payload["normal_score_calibration_v1"])
            if "normal_score_calibration_v1" in payload
            else None
        )
        if calibration is not None and threshold != calibration.review_raw:
            raise ValueError("Artifact threshold does not match the normal calibration anchor")
        model = _restore(payload).eval().to(resolve_device(device))
        return LoadedAnomalyArtifact(
            model,
            threshold,
            f"{payload['method']}-{model.backbone.name}-{digest[:16]}",
            calibration,
            payload.get("train_info", {}),
        )
    except FileNotFoundError as error:
        raise ModelNotFoundError(f"Anomaly artifact not found: {path}") from error
    except Exception as error:
        raise InferenceError(f"Unable to load anomaly artifact {path}: {error}") from error


def load_artifact(path: str | Path, device: str | torch.device = "auto") -> tuple[AnomalyModel, float, str]:
    """Return the fitted model, raw threshold and a version containing the artifact hash."""
    artifact = read_artifact(path, device)
    return artifact.model, artifact.threshold, artifact.version
