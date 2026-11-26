"""Exercise the DeepPCB demo, comparison recipe, and named evaluation entry point."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.cli import LINES, make_line_source
from app.services.inspector_factory import build_inspectors
from core.decision_engine import DecisionEngine
from core.errors import ErrorCode
from core.inspection_pipeline import InspectionPipeline, required_inspectors
from core.models import Frame, InspectionContext, InspectorOutput, Verdict
from core.recipe import Recipe
from core.recipe_manager import RecipeManager
from evaluation import decision_line_deeppcb
from scripts import build_demo_assets
from vision.preprocessing.image_io import save_image


def test_default_line_builds_and_inspects_without_model(
    tmp_path: Path, rng: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_name, _ = LINES["deeppcb"]
    assert recipe_name == "deeppcb_demo"
    recipe = RecipeManager(Path("configs/recipes")).load(recipe_name)
    assert recipe.golden_library is not None
    dataset = tmp_path / "PCBData"
    dataset.mkdir()
    image = rng.integers(0, 256, (640, 640, 3), dtype=np.uint8)
    for suffix in ("test", "temp"):
        save_image(dataset / f"board_{suffix}.jpg", image)
    (dataset / "test.txt").write_text("board.jpg board.txt\n", encoding="utf-8")
    (dataset / "board.txt").write_text("", encoding="utf-8")
    library = tmp_path / recipe.golden_library
    monkeypatch.setattr(build_demo_assets, "ROOT", tmp_path)
    monkeypatch.setattr(build_demo_assets, "DEEPPCB", dataset)
    monkeypatch.setattr(build_demo_assets, "GOLDEN_LIB", library)
    monkeypatch.setattr(build_demo_assets, "OUT", tmp_path / "processed")

    manifest = build_demo_assets.build_deeppcb(units=1, good_ratio=1.0, seed=7)
    monkeypatch.setitem(LINES, "deeppcb", (recipe_name, manifest))
    line_recipe, source = make_line_source("deeppcb", loop=False)
    source.open()
    try:
        frame = source.grab()
    finally:
        source.close()

    assert line_recipe == recipe.name
    assert frame is not None and frame.metadata["simulated"] is True
    assert frame.metadata["product_code"] == recipe.name
    assert (library / "board.jpg").resolve() == dataset / "board_temp.jpg"
    inspectors, statuses = build_inspectors(recipe, tmp_path)
    assert [(status.name, status.available) for status in statuses] == [("golden", True)]
    context = InspectionContext(product_code=line_recipe, fov_id=frame.metadata["fov_id"], simulated=True)
    result = InspectionPipeline(recipe, inspectors, DecisionEngine()).run(frame, context)
    assert [(output.inspector, output.ok) for output in result.outputs] == [("golden", True)]
    assert result.error_code == ErrorCode.NONE


def test_missing_detector_model_reports_path_and_blocks_pass(
    tmp_path: Path, rng: np.random.Generator, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("onnxruntime")
    manager = RecipeManager(Path("configs/recipes"))
    recipe = manager.load("deeppcb_golden_yolo")
    assert recipe.golden_library is not None and recipe.inspectors.detector_model is not None
    library = tmp_path / recipe.golden_library
    library.mkdir(parents=True)
    image = rng.integers(0, 256, (640, 640, 3), dtype=np.uint8)
    save_image(library / "board.png", image)
    frame = Frame(image, 1, "synthetic-test")
    context = InspectionContext(product_code=recipe.name, fov_id="board", simulated=True)

    baseline = manager.load("deeppcb_demo")
    inspectors, _ = build_inspectors(baseline, tmp_path)
    assert (
        InspectionPipeline(baseline, inspectors, DecisionEngine()).run(frame, context).verdict is Verdict.PASS
    )

    inspectors, statuses = build_inspectors(recipe, tmp_path)
    result = InspectionPipeline(recipe, inspectors, DecisionEngine()).run(frame, context)
    expected_path = tmp_path / recipe.inspectors.detector_model
    detector_status = next(status for status in statuses if status.name == "detector")
    assert not detector_status.available
    assert str(expected_path) in detector_status.detail
    assert str(expected_path) in caplog.text
    assert result.verdict is Verdict.REVIEW
    assert result.error_code == ErrorCode.MODEL_NOT_FOUND
    assert result.reasons == [f"SYSTEM_ERROR: detector: {detector_status.detail}"]


def test_empty_detector_output_requires_golden_for_pass() -> None:
    recipe = RecipeManager(Path("configs/recipes")).load("deeppcb_golden_yolo")
    decision = DecisionEngine().decide(
        [InspectorOutput("detector", True)], recipe.rules, required=required_inspectors(recipe)
    )
    assert decision.verdict is Verdict.REVIEW
    assert decision.reasons == ["MISSING_INSPECTOR: golden"]


def test_evaluation_entry_point_loads_both_named_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    dataset = tmp_path / "PCBData"
    output = tmp_path / "report.json"
    monkeypatch.setattr(
        sys, "argv", ["decision_line_deeppcb", "--dataset", str(dataset), "--output", str(output)]
    )
    monkeypatch.setattr(decision_line_deeppcb.cv2, "setNumThreads", lambda _threads: None)

    def inspect_recipes(path: Path, baseline: Recipe, combined: Recipe, library: Path) -> dict[str, int]:
        assert path == dataset and library.is_dir()
        assert baseline.name == "deeppcb_demo" and not baseline.inspectors.detector
        assert combined.name == "deeppcb_golden_yolo" and combined.inspectors.detector
        return {"pairs": 0}

    monkeypatch.setattr(decision_line_deeppcb, "evaluate", inspect_recipes)
    decision_line_deeppcb.main()
    assert json.loads(output.read_text(encoding="utf-8"))["pairs"] == 0
