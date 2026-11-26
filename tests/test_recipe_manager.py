"""Recipe validation, version history, and audit details."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from core.errors import RecipeError
from core.models import DefectSource
from core.recipe import DecisionRules, InspectorConfig, Recipe, TypeRule
from core.recipe_manager import RecipeManager, config_hash, validate_paths


def test_roundtrip_version_history_and_audit(tmp_path: Path) -> None:
    events: list[tuple[str, str, dict[str, Any]]] = []

    def audit(actor: str, action: str, details: dict[str, Any]) -> None:
        events.append((actor, action, details))

    manager = RecipeManager(tmp_path, audit)
    original = Recipe(name="bo_mạch", description="Thử nghiệm")
    assert manager.save(original, "operator").version == "1.0.0"
    assert manager.list() == ["bo_mạch"]
    assert manager.load(original.name) == original
    source = (tmp_path / "bo_mạch.yaml").read_bytes()
    changed = original.model_copy(update={"description": "Bản mới"})
    saved = manager.save(changed, "operator")
    assert saved.version == "1.0.1"
    assert manager.save(changed, "operator", "minor").version == "1.1.0"
    assert manager.save(changed, "operator", "major").version == "2.0.0"
    assert original.version == "1.0.0"
    history = tmp_path / ".history" / original.name
    assert (history / "1.0.0.yaml").read_bytes() == source
    manager.delete(original.name, "reviewer")
    assert manager.list() == []
    assert sorted(path.stem for path in history.glob("*.yaml")) == ["1.0.0", "1.0.1", "1.1.0", "2.0.0"]
    assert [action for _, action, _ in events] == ["save", "save", "save", "save", "delete"]
    assert events[1][2] == {
        "name": original.name,
        "old_version": "1.0.0",
        "new_version": "1.0.1",
        "diff": {
            "description": {"old": "Thử nghiệm", "new": "Bản mới"},
            "version": {"old": "1.0.0", "new": "1.0.1"},
        },
    }
    assert events[-1][:2] == ("reviewer", "delete")
    assert events[-1][2]["old_version"] == "2.0.0"
    assert events[-1][2]["new_version"] is None
    assert manager.save(original, "operator").version == "2.0.1"


@pytest.mark.parametrize(
    "data", ["name: [", "name: board\nboard_type: wrong", "name: board\nversion: '01.2.0'"]
)
def test_invalid_recipe(tmp_path: Path, data: str) -> None:
    (tmp_path / "board.yaml").write_text(data, encoding="utf-8")
    with pytest.raises(RecipeError, match="board|semantic version"):
        RecipeManager(tmp_path).load("board")


def test_recipe_name_must_stay_inside_recipe_directory(tmp_path: Path) -> None:
    with pytest.raises(RecipeError, match="Invalid recipe name"):
        RecipeManager(tmp_path).save(Recipe(name="../outside"), "operator")


def test_config_hash_is_canonical() -> None:
    one = TypeRule(max_count=1)
    two = TypeRule(max_count=2)
    recipe = Recipe(name="board", rules=DecisionRules(per_type={"open": one, "short": two}))
    reordered = Recipe(name="board", rules=DecisionRules(per_type={"short": two, "open": one}))
    assert len(config_hash(recipe)) == 12
    assert config_hash(recipe) == RecipeManager.config_hash(reordered)
    assert config_hash(recipe) != config_hash(recipe.model_copy(update={"version": "2.0.0"}))


def test_validate_paths_treats_golden_library_as_directory(tmp_path: Path) -> None:
    (tmp_path / "library").mkdir()
    (tmp_path / "model.onnx").touch()
    recipe = Recipe(
        name="board",
        golden_image="golden.png",
        golden_library="library",
        inspectors=InspectorConfig(detector_model="model.onnx", anomaly_model="missing.pt"),
    )
    warnings = validate_paths(recipe, tmp_path)
    assert [warning.split(":")[0] for warning in warnings] == ["golden_image", "anomaly_model"]


def test_checked_in_demo_recipes() -> None:
    manager = RecipeManager(Path("configs/recipes"))
    deep = manager.load("deeppcb_demo")
    combined = manager.load("deeppcb_golden_yolo")
    visa = manager.load("visa_pcb1_demo")
    assert deep.inspectors.golden and not deep.inspectors.detector and deep.rois[0].name == "BOARD"
    assert deep.inspectors.detector_model is None
    assert not deep.rules.per_source_fail_confidence
    assert deep.version == combined.version == "1.0.0"
    assert combined.inspectors.golden and combined.inspectors.detector
    assert combined.inspectors.detector_model == "models/deeppcb_yolo11n_official.onnx"
    assert (
        combined.inspectors.detector_conf
        == combined.rules.fail_confidence
        == deep.rules.fail_confidence
        == 0.60
    )
    assert combined.rules.per_source_fail_confidence == {DefectSource.DETECTOR: 0.80}
    assert combined.golden_library == deep.golden_library
    assert (combined.rois, combined.alignment) == (deep.rois, deep.alignment)
    assert visa.inspectors.anomaly and not visa.inspectors.golden
    assert 0 <= visa.rules.anomaly_review_threshold < visa.rules.anomaly_fail_threshold <= 1
    assert visa.rules.fail_confidence == visa.rules.anomaly_fail_threshold


@pytest.mark.parametrize("override", [{"detector": 0.24}, {"detector": 1.01}, {"typo": 0.80}])
def test_source_thresholds_are_validated(override: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="per_source_fail_confidence"):
        DecisionRules.model_validate({"per_source_fail_confidence": override})


def test_config_hash_preserves_legacy_recipe_identity() -> None:
    recipe = Recipe(name="legacy")
    legacy_data = recipe.model_dump(mode="json")
    del legacy_data["rules"]["per_source_fail_confidence"]
    legacy_json = json.dumps(legacy_data, sort_keys=True, separators=(",", ":")).encode()
    assert config_hash(recipe) == hashlib.sha256(legacy_json).hexdigest()[:12]

    overrides = {"rules": DecisionRules(per_source_fail_confidence={DefectSource.DETECTOR: 0.80})}
    assert config_hash(recipe.model_copy(update=overrides)) != config_hash(recipe)
