import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.prepare_deeppcb_yolo import duplicate_audit, prepare, read_index, read_labels
from scripts.prepare_soldef_yolo import prepare as prepare_soldef
from vision.detection.classes import DEEPPCB_CLASSES
from vision.preprocessing.image_io import load_image, save_image


@pytest.mark.data
@pytest.mark.parametrize("index,position", [("trainval", 0), ("trainval", 500), ("test", 499)])
def test_real_deeppcb_labels(index: str, position: int) -> None:
    source = Path("datasets/raw/deeppcb/PCBData")
    if not (source / f"{index}.txt").exists():
        pytest.skip("DeepPCB is absent")
    sample = read_index(source, index)[position]
    image, template = load_image(sample.test), load_image(sample.template)
    assert image.shape == template.shape
    h, w = image.shape[:2]
    boxes = read_labels(sample.labels, w, h)
    assert boxes
    for kind, cx, cy, bw, bh in boxes:
        assert kind in range(6)
        assert bw > 0 and bh > 0
        assert 0 <= cx - bw / 2 + 1e-9 < cx + bw / 2 <= 1 + 1e-9
        assert 0 <= cy - bh / 2 + 1e-9 < cy + bh / 2 <= 1 + 1e-9


def test_deeppcb_fixture(tmp_path: Path) -> None:
    source = tmp_path / "nguồn"
    for index, groups in (("trainval", range(4)), ("test", range(3, 5))):
        lines = []
        for group in groups:
            stem = f"{index}_{group}"
            prefix = source / f"group{group}"
            prefix.mkdir(parents=True, exist_ok=True)
            test = np.full((20, 40, 3), 100, np.uint8)
            golden = np.full_like(test, 60)
            save_image(prefix / f"{stem}_test.jpg", test)
            save_image(prefix / f"{stem}_temp.jpg", golden)
            (prefix / f"{stem}.txt").write_text("4, 2, 12, 10, 5\n")
            lines.append(f"group{group}/{stem}.jpg group{group}/{stem}.txt\n")
        (source / f"{index}.txt").write_text("".join(lines))
    output = tmp_path / "yolo"
    audit = prepare(source, output, tmp_path / "audit.json", "composite")
    protocols = audit["protocols"]
    assert all(not groups for groups in protocols["group_holdout"]["group_overlap"].values())
    assert not protocols["official"]["group_overlap"]["train/val"]
    assert protocols["official"]["splits"]["test"]["images"] == 2
    assert protocols["official"]["near_duplicates"]["train/test"]["count"] > 0
    labels = next((output / "official/labels/test").glob("*.txt"))
    assert list(map(float, labels.read_text().split())) == [4, 0.2, 0.3, 0.2, 0.4]
    composed = output / "official/images/test" / f"{labels.stem}.png"
    assert load_image(composed)[0, 0].tolist() == [100, 60, 40]
    assert (output / "official/negatives/test" / f"{labels.stem}.jpg").is_symlink()
    assert yaml.safe_load((output / "official/data.yaml").read_text())["names"] == list(DEEPPCB_CLASSES)
    with pytest.raises(ValueError, match="Different dataset settings"):
        prepare(source, output, tmp_path / "wrong.json", "test")


def test_invalid_labels_fail(tmp_path: Path) -> None:
    labels = tmp_path / "bad.txt"
    for row in ("2 2 2 5 1", "2 2 4 8 7", "-1 1 3 4 1"):
        labels.write_text(row)
        with pytest.raises(ValueError, match="bad.txt:1"):
            read_labels(labels, 8, 8)


def test_duplicate_cutoff() -> None:
    hashes = {"a": 0, "b": 15, "c": 31}
    cross = duplicate_audit({"train": ["a"], "test": ["b", "c"]}, hashes)
    assert cross["train/test"] == {"count": 1, "pairs": [("a", "b", 4)]}


def test_soldef_labelme_fixture(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for index, board in enumerate(("B1", "B1", "B2", "B3", "B4")):
        name = f"view{index}.png"
        save_image(source / name, np.zeros((20, 40, 3), np.uint8))
        (source / f"view{index}.json").write_text(
            json.dumps(
                {
                    "board_id": board,
                    "imagePath": f"some\\directory\\{name}",
                    "shapes": [
                        {"label": "poor_solder", "points": [[4, 2], [12, 2], [10, 10]]},
                        {"label": "good", "shape_type": "rectangle", "points": [[12, 10], [20, 14]]},
                    ],
                }
            )
        )
    output = tmp_path / "soldef"
    audit = prepare_soldef(source, output, tmp_path / "soldef_audit.json")
    assert audit["protocol"] == "soldef_grouped"
    assert all(
        set(first["groups"]).isdisjoint(second["groups"])
        for first, second in combinations(audit["splits"].values(), 2)
    )
    assert yaml.safe_load((output / "data.yaml").read_text())["names"] == ["good", "poor_solder"]
    first = next((output / "labels/train").glob("*.txt"))
    assert [list(map(float, row.split())) for row in first.read_text().splitlines()] == [
        [1, 0.2, 0.3, 0.2, 0.4],
        [0, 0.4, 0.6, 0.2, 0.2],
    ]
