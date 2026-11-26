"""Check artifact-gated PCB2 fusion and its fail-safe decision path."""

from pathlib import Path

import numpy as np
import pytest
import torch

from app.services.inspector_factory import build_inspectors
from core.decision_engine import DecisionEngine
from core.errors import AlignmentError, ErrorCode, InferenceError
from core.models import InspectionContext, Verdict
from core.recipe import DecisionRules, Recipe
from core.recipe_manager import RecipeManager
from vision.anomaly.artifact import read_artifact, save_artifact
from vision.anomaly.backbone import FeatureBackbone
from vision.anomaly.calibration import normal_score_calibration
from vision.anomaly.fusion import GoldenBlobScore, GoldenFusion
from vision.anomaly.inspector import AnomalyInspector
from vision.anomaly.patchcore import PatchCore


@pytest.fixture
def fusion_inspector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AnomalyInspector:
    model = PatchCore(FeatureBackbone(weights=None, device="cpu"), image_size=16)
    model.memory_bank = torch.zeros((1, model.backbone.channels))
    image = np.zeros((16, 16, 3), np.uint8)
    golden = GoldenBlobScore(image, np.ones((16, 16), bool), image, image)
    patch_calibration = normal_score_calibration([0.3, 0.7, 1.2])
    golden_calibration = normal_score_calibration([0.1, 0.3, 0.5])
    fusion = GoldenFusion(golden, golden_calibration, normal_score_calibration([0.1, 0.3, 0.6]), 0.5)
    path = save_artifact(
        tmp_path / "fusion.pt",
        model,
        threshold=patch_calibration.review_raw,
        normalization_stats={},
        train_info={},
        calibration=patch_calibration,
        fusion=fusion,
    )

    def no_cuda_probe() -> bool:
        raise AssertionError("A CPU fusion artifact must not probe CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", no_cuda_probe)
    recipe = Recipe(
        name="pcb2_test",
        inspectors={"golden": False, "anomaly": True, "anomaly_model": path.name},
    )
    inspectors, status = build_inspectors(recipe, tmp_path)
    assert status[0].available
    inspector = inspectors[0]
    assert isinstance(inspector, AnomalyInspector)
    assert inspector.fusion is not None
    assert str(inspector.model.backbone.device) == "cpu"
    return inspector


def test_factory_restores_fused_image_score_only(
    fusion_inspector: AnomalyInspector, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.zeros((16, 16, 3), np.uint8)
    anomaly_map = np.full((16, 16), 10.0, np.float32)
    monkeypatch.setattr(fusion_inspector.model, "predict", lambda _: (1.2, anomaly_map))
    monkeypatch.setattr(GoldenBlobScore, "score", lambda _, image: 0.2)
    patch = fusion_inspector.calibration
    fusion = fusion_inspector.fusion
    assert patch is not None and fusion is not None
    expected = fusion.calibration.normalize(
        (patch.normalize(1.2) + fusion.golden_calibration.normalize(0.2)) / 2
    )
    result = fusion_inspector.inspect(image, InspectionContext("pcb2_test"))
    assert result.ok
    assert result.anomaly_score == pytest.approx(expected)
    assert result.extra["anomaly_map_source"] == "patchcore"
    assert not result.defects
    np.testing.assert_array_equal(result.anomaly_map, patch.normalize(anomaly_map))


@pytest.mark.parametrize(
    ("branch", "code"),
    [
        ("patchcore", ErrorCode.MODEL_INFERENCE_FAILED),
        ("golden", ErrorCode.ALIGNMENT_FAILED),
        ("golden_nonfinite", ErrorCode.MODEL_INFERENCE_FAILED),
    ],
)
def test_fusion_branch_errors_hold_board(
    fusion_inspector: AnomalyInspector, monkeypatch: pytest.MonkeyPatch, branch: str, code: ErrorCode
) -> None:
    image = np.zeros((16, 16, 3), np.uint8)

    def predict(_: np.ndarray) -> tuple[float, np.ndarray]:
        if branch == "patchcore":
            raise RuntimeError("Broken PatchCore model")
        return 0.1, np.zeros((16, 16), np.float32)

    def score(_: GoldenBlobScore, _image: np.ndarray) -> float:
        if branch == "golden":
            raise AlignmentError("Failed golden registration")
        return float("nan")

    monkeypatch.setattr(fusion_inspector.model, "predict", predict)
    monkeypatch.setattr(GoldenBlobScore, "score", score)
    result = fusion_inspector.inspect(image, InspectionContext("pcb2_test"))
    assert not result.ok
    assert result.error_code == code
    assert result.anomaly_score is None
    assert DecisionEngine().decide([result], DecisionRules(), required={"anomaly"}).verdict == Verdict.REVIEW


def test_only_the_pcb2_fusion_recipe_targets_the_fused_artifact() -> None:
    recipes = Path(__file__).resolve().parents[1] / "configs/recipes"
    manager = RecipeManager(recipes)
    path = "models/patchcore_visa_pcb2_fusion.pt"
    uses_fusion = [
        recipe.name
        for file in sorted(recipes.glob("*.yaml"))
        if (recipe := manager.load(file.stem)).inspectors.anomaly_model == path
    ]
    assert uses_fusion == ["visa_pcb2_fusion_demo"]


def test_missing_fusion_config_fails_closed(fusion_inspector: AnomalyInspector, tmp_path: Path) -> None:
    path = tmp_path / "fusion.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    del payload["golden_fusion_v1"]
    torch.save(payload, path)
    with pytest.raises(InferenceError, match="version and golden fusion configuration disagree"):
        read_artifact(path, "cpu")
