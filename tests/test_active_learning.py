"""Exercise the inspection-to-training loop on synthetic images in temporary datasets."""

import json
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from core.models import (
    BBox,
    Defect,
    DefectSource,
    InspectionContext,
    InspectionResult,
    InspectorOutput,
    Verdict,
)
from database.models import OperatorReview
from database.repository import InspectionRepository
from database.session import create_db
from training.active_learning.export import export_inspections
from training.active_learning.merge import merge_annotations
from vision.preprocessing.image_io import save_image

START = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[InspectionRepository]:
    db = create_db(f"sqlite:///{tmp_path / 'history.db'}")
    try:
        yield InspectionRepository(db)
    finally:
        db.close()


@pytest.fixture
def data_yaml(tmp_path: Path) -> Path:
    base = tmp_path / "pcb"
    for index, split in enumerate(("train", "val", "test"), start=1):
        image = base / "images" / split / "original.png"
        if split == "test":
            external = _image(tmp_path / "raw" / "external.png", index)
            image.parent.mkdir(parents=True)
            image.symlink_to(Path("../../../raw") / external.name)
        else:
            _image(image, index)
        label = base / "labels" / split / "original.txt"
        label.parent.mkdir(parents=True)
        label.write_text("1 0.5 0.5 0.25 0.25\n", encoding="utf-8")
    path = base / "data.yaml"
    path.write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames: {1: open, 0: short}\n",
        encoding="utf-8",
    )
    return path


def _image(path: Path, value: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(path, np.full((20, 40, 3), value, dtype=np.uint8))
    return path


def _inspection(
    repo: InspectionRepository,
    inspection_id: str,
    image: str | None,
    *,
    verdict: Verdict = Verdict.REVIEW,
    start: datetime = START,
    recipe: str = "pcb",
    version: str = "baseline",
    defects: list[Defect] | None = None,
) -> None:
    repo.save_result(
        InspectionResult(
            inspection_id=inspection_id,
            context=InspectionContext("pcb", serial_number=f"SN-{inspection_id}", simulated=True),
            recipe_name=recipe,
            recipe_version=version,
            verdict=verdict,
            reasons=[],
            defects=defects or [],
            outputs=[InspectorOutput("detector", True, model_version="fixture")],
            started_at=start.timestamp(),
            total_ms=0.0,
            image_path=image,
            result_image_path="different-annotated-image.png",
        )
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _labelme(path: Path, label: str, points: list[list[float]]) -> Path:
    annotation = path.with_suffix(".json")
    _write_json(
        annotation,
        {"imagePath": path.name, "shapes": [{"label": label, "shape_type": "rectangle", "points": points}]},
    )
    return annotation


def test_export_selection_and_metadata(repo: InspectionRepository, data_yaml: Path, tmp_path: Path) -> None:
    image = _image(tmp_path / "ảnh bo" / "raw.png", 10)
    relative = str(image.relative_to(tmp_path))
    _inspection(repo, "review", relative)
    _inspection(repo, "reviewed", relative)
    repo.add_review("reviewed", "operator", Verdict.FAIL)
    repo.add_review("reviewed", "operator", Verdict.PASS)
    _inspection(repo, "pass", relative, verdict=Verdict.PASS)
    _inspection(repo, "fail", relative, verdict=Verdict.FAIL)
    _inspection(repo, "overridden", relative, verdict=Verdict.FAIL)
    overridden = repo.get("overridden")
    assert overridden is not None
    with repo.db.session() as session:
        # Simulate imported review history outside the current add_review contract.
        session.add(
            OperatorReview(
                inspection_id=overridden.id,
                ts=START,
                operator="operator",
                final_verdict=Verdict.PASS,
                comment="",
            )
        )
    _inspection(repo, "older", relative, start=START - timedelta(seconds=1))
    _inspection(repo, "at-end", relative, start=START + timedelta(days=1))
    _inspection(repo, "other-recipe", relative, recipe="other")
    _inspection(repo, "other-version", relative, version="alternate")
    _inspection(repo, "missing", None)

    output = tmp_path / "labels"
    manifest = export_inspections(
        repo,
        data_yaml,
        output,
        start=START,
        end=START + timedelta(days=1),
        recipe="pcb",
        recipe_version="baseline",
        image_root=tmp_path,
    )
    assert manifest == _read_json(output / "manifest.json")
    assert manifest["prelabels_machine_generated"] is True
    assert manifest["class_names"] == ["short", "open"]
    assert manifest["skipped"] == [{"inspection_id": "missing", "reason": "no_source_image"}]
    rows = {row["inspection_id"]: row for row in manifest["inspections"]}
    assert set(rows) == {"review", "reviewed", "overridden"}
    assert rows["review"]["operator_final_verdict"] is None
    assert (rows["overridden"]["verdict"], rows["overridden"]["operator_final_verdict"]) == ("FAIL", "PASS")
    reviewed = rows["reviewed"]
    assert reviewed["operator_final_verdict"] == "PASS" and reviewed["verdict"] == "REVIEW"
    assert reviewed["serial_number"] == "SN-reviewed"
    assert (reviewed["recipe_name"], reviewed["recipe_version"]) == ("pcb", "baseline")
    assert reviewed["model_versions"] == {"detector": "fixture"}
    assert reviewed["simulated"] is True
    assert reviewed["image_sha256"] == sha256(image.read_bytes()).hexdigest()
    assert (output / reviewed["image_path"]).read_bytes() == image.read_bytes()

    fails = export_inspections(
        repo, data_yaml, tmp_path / "failures", verdict=Verdict.FAIL, image_root=tmp_path
    )
    assert [row["inspection_id"] for row in fails["inspections"]] == ["overridden", "fail"]


def test_export_to_merge_roundtrip(repo: InspectionRepository, data_yaml: Path, tmp_path: Path) -> None:
    image = _image(tmp_path / "raw.png", 10)
    defects = [
        Defect("open", 0.75, BBox(4, 2, 12, 6), DefectSource.DETECTOR),
        Defect("short", 0.50, BBox(36, 16, 4, 4), DefectSource.GOLDEN),
        Defect("anomaly", 0.25, BBox(0, 0, 4, 4), DefectSource.ANOMALY),
        Defect("short", 0.60, BBox(40, 20, 4, 4), DefectSource.DETECTOR),
    ]
    _inspection(repo, "roundtrip", str(image), defects=defects)
    _inspection(repo, "good", str(_image(tmp_path / "good.png", 11)))
    _inspection(repo, "pending", str(_image(tmp_path / "pending.png", 12)))
    labels_folder = tmp_path / "labels"
    _run_cli(
        "export",
        "--db-url",
        f"sqlite:///{tmp_path / 'history.db'}",
        "--data",
        str(data_yaml),
        "--output",
        str(labels_folder),
    )
    rows = {row["inspection_id"]: row for row in _read_json(labels_folder / "manifest.json")["inspections"]}
    row = rows["roundtrip"]
    assert [entry["reason"] for entry in row["skipped_defects"]] == [
        "outside_detector_classes",
        "invalid_box",
    ]
    prelabels = (labels_folder / row["yolo_path"]).read_text(encoding="utf-8")
    assert prelabels.splitlines() == [
        "1 0.250000000 0.250000000 0.300000000 0.300000000",
        "0 0.950000000 0.900000000 0.100000000 0.200000000",
    ]
    path = labels_folder / row["labelme_path"]
    annotation = _read_json(path)
    assert annotation["flags"] == {"reviewed": False}
    assert annotation["shapes"][0]["label"] == "open"
    assert annotation["shapes"][0]["points"] == [[4, 2], [16, 8]]
    # Reversed corners are the same rectangle in LabelMe.
    annotation["shapes"][0]["points"].reverse()
    annotation["flags"]["reviewed"] = True
    _write_json(path, annotation)
    path = labels_folder / rows["good"]["labelme_path"]
    good = _read_json(path)
    assert good["shapes"] == []
    good["flags"]["reviewed"] = True
    _write_json(path, good)

    output_root = tmp_path / "processed"
    _run_cli(
        "merge",
        "--labels",
        str(labels_folder),
        "--base-data",
        str(data_yaml),
        "--output-root",
        str(output_root),
    )
    output = output_root / "pcb_al_1"
    summary = _read_json(output / "merge_summary.json")
    assert summary["added_count"] == 2
    assert summary["negative_count"] == 1
    assert summary["pending"] == [rows["pending"]["labelme_path"]]
    added = {item["inspection_id"]: item for item in summary["added"]}
    assert (output / added["roundtrip"]["label"]).read_text(encoding="utf-8") == prelabels
    assert (output / added["good"]["label"]).read_bytes() == b""
    assert added["roundtrip"]["simulated"] is True
    assert (output / added["roundtrip"]["image"]).read_bytes() == image.read_bytes()


def test_merge_rejects_changed_export_image(
    repo: InspectionRepository, data_yaml: Path, tmp_path: Path
) -> None:
    image = _image(tmp_path / "raw.png", 10)
    _inspection(repo, "changed", str(image))
    source = tmp_path / "labels"
    row = export_inspections(repo, data_yaml, source)["inspections"][0]
    path = source / row["labelme_path"]
    annotation = _read_json(path)
    annotation["flags"]["reviewed"] = True
    _write_json(path, annotation)
    _image(source / row["image_path"], 11)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        merge_annotations(source, data_yaml, output_root=tmp_path / "processed")


@pytest.mark.parametrize(
    ("label", "points", "message"),
    [
        ("unlisted", [[0, 0], [40, 20]], "Unknown detector class"),
        ("short", [[-1, 0], [40, 20]], "Invalid box"),
        ("open", [[0, 0], [40, 21]], "Invalid box"),
        ("open", [[0, 0], [0, 20]], "Invalid box"),
    ],
)
def test_merge_rejects_invalid_batch(
    data_yaml: Path, tmp_path: Path, label: str, points: list[list[float]], message: str
) -> None:
    source = tmp_path / "labelme"
    _labelme(_image(source / "a-valid.png", 10), "short", [[0, 0], [40, 20]])
    _labelme(_image(source / "z-invalid.png", 11), label, points)
    output_root = tmp_path / "processed"
    with pytest.raises(ValueError, match=message):
        merge_annotations(source, data_yaml, output_root=output_root)
    assert list(output_root.iterdir()) == []


def test_merge_deduplicates_across_splits_and_versions(data_yaml: Path, tmp_path: Path) -> None:
    source = tmp_path / "labelme"
    for name, value in (("same-train", 1), ("same-val", 2), ("same-test", 3), ("new", 10), ("new-copy", 10)):
        _labelme(_image(source / f"{name}.png", value), "short", [[0, 0], [40, 20]])
    output_root = tmp_path / "processed"
    output = merge_annotations(source, data_yaml, output_root=output_root)
    summary = _read_json(output / "merge_summary.json")
    assert output.name == "pcb_al_1"
    assert summary["added_count"] == 1 and summary["duplicate_count"] == 4
    assert {item["matches"] for item in summary["duplicates"]} == {
        "images/train/original.png",
        "images/val/original.png",
        "images/test/original.png",
        summary["added"][0]["image"],
    }
    assert len(list((output / "images" / "train").iterdir())) == 2
    assert len(list((data_yaml.parent / "images" / "train").iterdir())) == 1
    for split in ("val", "test"):
        for kind, filename in (("images", "original.png"), ("labels", "original.txt")):
            old_dir = data_yaml.parent / kind / split
            new_dir = output / kind / split
            assert [path.name for path in new_dir.iterdir()] == [filename]
            assert (new_dir / filename).read_bytes() == (old_dir / filename).read_bytes()
    assert yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8")) == yaml.safe_load(
        data_yaml.read_text(encoding="utf-8")
    )

    next_output = merge_annotations(source, output / "data.yaml", output_root=output_root)
    assert next_output.name == "pcb_al_2"
    next_summary = _read_json(next_output / "merge_summary.json")
    assert next_summary["added_count"] == 0 and next_summary["duplicate_count"] == 5


@pytest.mark.parametrize("module", ["export", "merge"])
def test_cli_help(module: str) -> None:
    assert "usage:" in _run_cli(module, "--help")


def _run_cli(module: str, *args: str) -> str:
    command = [sys.executable, "-m", f"training.active_learning.{module}", *args]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=5)
    return result.stdout
