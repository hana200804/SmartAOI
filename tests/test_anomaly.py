"""CPU and opt-in VisA checks for the anomaly inspector and models."""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from core.errors import ErrorCode, InferenceError, ModelNotFoundError
from core.models import DefectSource, InspectionContext
from core.recipe_manager import RecipeManager
from evaluation.anomaly_eval_visa import auroc
from scripts.download_visa import safe_path
from vision.anomaly.artifact import AnomalyModel, load_artifact, read_artifact, save_artifact
from vision.anomaly.backbone import FeatureBackbone
from vision.anomaly.calibration import (
    labeled_thresholds,
    normal_score_calibration,
    normal_threshold,
    normalize,
)
from vision.anomaly.inspector import AnomalyInspector
from vision.anomaly.padim import PaDiM
from vision.anomaly.patchcore import PatchCore


@pytest.fixture(scope="module", autouse=True)
def cpu_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def boards() -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(52)
    board = np.full((80, 96, 3), (40, 75, 30), np.uint8)
    board[8:11, 18:80] = (120, 175, 190)
    board[62:65, 18:80] = (120, 175, 190)
    board[10:63, 18:21] = (120, 175, 190)
    for x in (25, 38, 66):
        board[17:26, x : x + 7] = (165, 180, 195)
    images = [board + rng.integers(0, 6, board.shape, dtype=np.uint8) for _ in range(11)]
    blob = images[-1].copy()
    blob[36:61, 40:74] = (240, 20, 235)
    return images[:10], images[-1], blob


@pytest.fixture(scope="module", params=[PatchCore, PaDiM], ids=["patchcore", "padim"])
def fitted_model(
    request: pytest.FixtureRequest, boards: tuple[list[np.ndarray], np.ndarray, np.ndarray]
) -> AnomalyModel:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        backbone = FeatureBackbone(weights=None, device="cpu")
    if request.param is PatchCore:
        model = PatchCore(backbone, image_size=80, coreset_ratio=0.2, batch_size=3, k=3, candidate_limit=700)
    else:
        model = PaDiM(backbone, d=16, image_size=80, batch_size=3)
    model.fit(iter(boards[0]))
    return model


def test_synthetic_localization_and_batch(
    fitted_model: AnomalyModel, boards: tuple[list[np.ndarray], np.ndarray, np.ndarray]
) -> None:
    _, normal, blob = boards
    (normal_score, _), (blob_score, anomaly_map) = fitted_model.predict_batch([normal, blob])
    assert blob_score > normal_score
    assert anomaly_map.shape == blob.shape[:2]
    assert anomaly_map.dtype == np.float32
    y, x = np.unravel_index(anomaly_map.argmax(), anomaly_map.shape)
    assert 36 <= y < 61 and 40 <= x < 74, (y, x)
    # float32 conv kernels differ with batch size / thread scheduling (~1e-5 relative observed),
    # so single vs batched scores agree to 1e-4, not bit-exactly.
    assert fitted_model.predict(blob)[0] == pytest.approx(blob_score, rel=1e-4)
    assert fitted_model.predict_batch([]) == []


def test_patchcore_reservoir_matches_global_priority_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    backbone = FeatureBackbone(weights=None, device="cpu")

    def features(images: Sequence[np.ndarray], _image_size: int) -> torch.Tensor:
        starts = torch.tensor([int(image[0, 0, 0]) for image in images])
        ids = starts[:, None] + torch.arange(4)
        return ids.reshape(-1, 1, 2, 2).expand(-1, backbone.channels, -1, -1).float()

    monkeypatch.setattr(backbone, "forward", features)
    model = PatchCore(backbone, image_size=16, candidate_limit=7, batch_size=2, coreset_ratio=1)
    images = [np.full((16, 16, 3), i * 4, np.uint8) for i in range(5)]
    model.fit(iter(images))

    generator = torch.Generator().manual_seed(model.seed)
    priorities = torch.cat(
        [torch.rand(count, generator=generator, dtype=torch.float64) for count in (8, 8, 4)]
    )
    assert model.memory_bank is not None
    selected_ids = model.memory_bank[:, 0].sort().values
    expected_ids = priorities.topk(model.candidate_limit).indices.sort().values
    torch.testing.assert_close(selected_ids, expected_ids.float())


def test_calibration_and_ties() -> None:
    assert normal_threshold([1, 2, 3, 4], 75) == pytest.approx(3.25)
    assert normal_threshold([0, 0]) > 0
    scores = [0.1, 0.4, 0.4, 0.7, 0.8, 0.9]
    labels = [0, 0, 1, 0, 1, 1]
    result = labeled_thresholds(scores, labels)
    assert result.f1_threshold == 0.8
    assert result.f1_max == 0.8
    assert result.recall_threshold == 0.4
    np.testing.assert_allclose(auroc(np.asarray(scores), np.asarray(labels)), 7.5 / 9)
    raw = np.asarray([0, 0.5, 1, 1.5, 2, 3], dtype=np.float32)
    normalized = normalize(raw, 1.0)
    assert (np.diff(normalized) >= 0).all()
    np.testing.assert_array_equal(normalized, [0, 0.25, 0.5, 0.75, 1, 1])
    with pytest.raises(ValueError):
        labeled_thresholds([0, 1], [1, 1])


@pytest.mark.parametrize("scores", [[1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.0]])
def test_normal_score_sigmoid(scores: list[float]) -> None:
    calibration = normal_score_calibration(scores)
    assert calibration.count == len(scores)
    assert calibration.normalize(calibration.review_raw) == 0.5
    assert calibration.normalize(calibration.fail_raw) > 0.5
    raw = np.linspace(0, calibration.fail_raw + 1, 101, dtype=np.float32)
    normalized = calibration.normalize(raw)
    assert normalized.dtype == np.float32
    assert (np.diff(normalized) >= 0).all()
    assert 0 <= normalized[0] < normalized[-1] <= 1


def test_calibrated_artifact_roundtrip(
    fitted_model: AnomalyModel, boards: tuple[list[np.ndarray], np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    _, normal, defect = boards
    calibration = normal_score_calibration([fitted_model.predict(image)[0] for image in boards[0][:4]])
    path = save_artifact(
        tmp_path / "calibrated.pt",
        fitted_model,
        threshold=calibration.review_raw,
        normalization_stats={"percentile": 90.0},
        train_info={"calibration_normal": calibration.count},
        calibration=calibration,
    )
    artifact = read_artifact(path, "cpu")
    assert artifact.calibration == calibration
    assert artifact.train_info == {"calibration_normal": calibration.count}
    inspector = AnomalyInspector.from_artifact(path, device="cpu")
    for image in (normal, defect):
        output = inspector.inspect(image, InspectionContext("PCB-SYNTHETIC"))
        assert output.ok
        score, anomaly_map = fitted_model.predict(image)
        assert output.anomaly_score == calibration.normalize(score)
        np.testing.assert_array_equal(output.anomaly_map, calibration.normalize(anomaly_map))


@pytest.mark.parametrize("board", ("pcb1", "pcb2", "pcb3", "pcb4"))
def test_visa_demo_recipe_thresholds(board: str) -> None:
    root = Path(__file__).resolve().parents[1]
    name = f"visa_{board}_demo"
    recipe = RecipeManager(root / "configs/recipes").load(name)
    assert recipe.inspectors.anomaly and not recipe.inspectors.golden
    assert recipe.inspectors.anomaly_model == f"models/patchcore_visa_{board}.pt"
    assert recipe.rules.anomaly_review_threshold == 0.5
    assert 0.5 < recipe.rules.anomaly_fail_threshold <= 1.0
    assert recipe.rules.fail_confidence == recipe.rules.anomaly_fail_threshold
    assert recipe.rules.on_system_error == "REVIEW"


def test_artifact_and_inspector(
    fitted_model: AnomalyModel, boards: tuple[list[np.ndarray], np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    _, normal, blob = boards
    raw_score, raw_map = fitted_model.predict(blob)
    threshold = 0.5 * float(raw_map.max())
    path = save_artifact(
        tmp_path / "anomaly.pt",
        fitted_model,
        threshold=threshold,
        normalization_stats={"percentile": 95.0},
        train_info={"fit_normal": len(boards[0])},
    )
    restored, loaded_threshold, version = load_artifact(path, device="cpu")
    score, anomaly_map = restored.predict(blob)
    assert score == raw_score
    np.testing.assert_array_equal(raw_map, anomaly_map)
    assert loaded_threshold == threshold
    assert version.split("-")[1] == "resnet18"
    assert len(version.split("-")[-1]) == 16

    inspector = AnomalyInspector.from_artifact(path, device="cpu", pixel_threshold=0.8, min_area=5)
    inspector.warmup()
    context = InspectionContext("PCB-SYNTHETIC")
    good = inspector.inspect(normal, context)
    defect = inspector.inspect(blob, context)
    assert good.ok and defect.ok
    assert good.anomaly_score < defect.anomaly_score
    assert defect.anomaly_score == normalize(raw_score, threshold)
    assert defect.extra == {"raw_score": raw_score, "threshold": threshold}
    assert defect.model_version == version
    assert defect.anomaly_map.shape == blob.shape[:2]
    assert defect.anomaly_map.dtype == np.float32
    assert any(
        d.source is DefectSource.ANOMALY and d.bbox.x <= 54 < d.bbox.x + d.bbox.w for d in defect.defects
    )

    for invalid in (np.empty((0, 4, 3), np.uint8), np.zeros((4, 4), np.uint8), blob.astype(np.float32)):
        failure = inspector.inspect(invalid, context)
        assert not failure.ok and failure.error_code == ErrorCode.IMAGE_INVALID
    restored = inspector.model
    if isinstance(restored, PatchCore):
        restored.memory_bank = None
    else:
        restored.precision = None
    failure = inspector.inspect(blob, context)
    assert not failure.ok and failure.error_code == ErrorCode.MODEL_INFERENCE_FAILED


def test_invalid_artifact(tmp_path: Path) -> None:
    path = tmp_path / "artifact.pt"
    with pytest.raises(ModelNotFoundError):
        AnomalyInspector.from_artifact(path, device="cpu")
    path.write_bytes(b"invalid-pt")
    with pytest.raises(InferenceError):
        AnomalyInspector.from_artifact(path, device="cpu")


@pytest.mark.parametrize("path", ["/outside", "pcb1/../outside", r"C:\outside"])
def test_unsafe_archive_paths(path: str) -> None:
    with pytest.raises(ValueError, match="Unsafe VisA path"):
        safe_path(path)


@pytest.mark.data
def test_saved_artifact_on_two_visa_images() -> None:
    root = Path(__file__).resolve().parents[1]
    visa = root / "datasets/raw/visa"
    csv_path = visa / "split_csv/1cls.csv"
    artifacts = sorted((root / "models").glob("*_visa_pcb[1-4].pt"))
    if not csv_path.is_file() or not artifacts:
        pytest.skip("VisA and a saved anomaly artifact are required")
    artifact = artifacts[0]
    board = artifact.stem.rsplit("_", 1)[-1]
    selected = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["object"] == board and row["split"] == "test":
                path = visa / row["image"]
                if path.is_file():
                    selected.setdefault(row["label"], path)
    if not {"normal", "anomaly"} <= selected.keys():
        pytest.skip(f"Real VisA test images are missing for {board}")
    inspector = AnomalyInspector.from_artifact(artifact, device="cpu")
    for path in selected.values():
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        output = inspector.inspect(image, InspectionContext(board))
        assert output.ok
        assert 0 <= output.anomaly_score <= 1
        assert output.anomaly_map.shape == image.shape[:2]
