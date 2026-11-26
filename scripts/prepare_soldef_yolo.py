"""Convert SolDef_AI LabelMe polygons and rectangles to YOLO boxes."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import numpy as np

from scripts.prepare_deeppcb_yolo import (
    SPLITS,
    dhash,
    duplicate_audit,
    link_image,
    normalize_box,
    select_groups,
    write_data_yaml,
    write_labels,
)
from vision.preprocessing.image_io import load_image, save_image, validate_image


@dataclass(frozen=True)
class Annotation:
    key: str
    group: str | None
    path: Path
    image_path: Path
    doc: dict[str, Any]


def read_annotation(path: Path, root: Path, group_regex: re.Pattern[str] | None) -> Annotation | None:
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or "shapes" not in doc or "imagePath" not in doc:
        return None
    relative = path.relative_to(root).as_posix()
    image_name = PureWindowsPath(doc["imagePath"])
    image_path = path.parent / image_name.as_posix()
    if not image_path.is_file():
        image_path = path.with_name(image_name.name)
    key = f"{path.stem}_{hashlib.sha256(relative.encode()).hexdigest()[:12]}"
    group = doc.get("board_id") or doc.get("pcb_id")
    if group_regex is not None:
        match = group_regex.search(relative)
        if match is None or not match.group(1):
            raise ValueError(f"Board group regex did not match {relative}")
        group = match.group(1)
    return Annotation(key, str(group) if group is not None else None, path, image_path, doc)


def decode_image(annotation: Annotation) -> np.ndarray:
    if annotation.image_path.is_file():
        return load_image(annotation.image_path)
    encoded = annotation.doc.get("imageData")
    if not encoded:
        raise FileNotFoundError(f"No image file or embedded image data in {annotation.path}")
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    validate_image(image)
    return image


def shape_box(shape: dict[str, Any]) -> tuple[float, float, float, float]:
    kind = shape.get("shape_type") or "polygon"
    points = np.asarray(shape["points"], dtype=float)
    if (
        kind not in ("rectangle", "polygon")
        or points.ndim != 2
        or points.shape[1] != 2
        or not np.isfinite(points).all()
        or (len(points) != 2 if kind == "rectangle" else len(points) < 3)
    ):
        raise ValueError(f"Invalid or unsupported LabelMe {kind} shape")
    low = points.min(axis=0)
    high = points.max(axis=0)
    return float(low[0]), float(low[1]), float(high[0]), float(high[1])


def prepare(
    source: Path, output: Path, report_path: Path, seed: int = 1234, group_regex: str | None = None
) -> dict:
    regex = re.compile(group_regex) if group_regex else None
    if regex is not None and regex.groups != 1:
        raise ValueError("--group-regex must have exactly one capture group")
    annotations = [
        annotation
        for path in sorted(source.rglob("*.json"))
        if (annotation := read_annotation(path, source, regex)) is not None
    ]
    if not annotations:
        raise ValueError(f"No LabelMe image annotations in {source}")
    names = tuple(sorted({shape["label"] for item in annotations for shape in item.doc["shapes"]}))
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Expected nonempty string class names in LabelMe annotations")
    class_ids = {name: index for index, name in enumerate(names)}
    grouped = any(item.group is not None for item in annotations)
    if grouped and any(item.group is None for item in annotations):
        raise ValueError("Board grouping metadata is partial. Supply a complete --group-regex.")
    groups = {item.key: item.group if item.group is not None else item.key for item in annotations}
    test_groups = select_groups(list(groups.values()), 0.20, seed)
    val_groups = select_groups([group for group in groups.values() if group not in test_groups], 0.10, seed)
    group_lists = {
        "val": val_groups,
        "test": test_groups,
        "train": set(groups.values()) - val_groups - test_groups,
    }
    info = {
        "protocol": "soldef_grouped" if grouped else "soldef_image_split",
        "input_mode": "test",
        "seed": seed,
    }
    hashes: dict[str, int] = {}
    keys = {split: [] for split in SPLITS}
    details = {}
    for split in SPLITS:
        images, labels = output / "images" / split, output / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        members = [item for item in annotations if groups[item.key] in group_lists[split]]
        if any(path.stem not in {item.key for item in members} for path in images.iterdir()):
            raise ValueError(f"Stale dataset files in {images}. Prepare into a new output directory.")
        counts: Counter[int] = Counter()
        backgrounds = 0
        for item in members:
            image = decode_image(item)
            h, w = image.shape[:2]
            try:
                boxes = [
                    normalize_box(class_ids[shape["label"]], shape_box(shape), w, h)
                    for shape in item.doc["shapes"]
                ]
            except ValueError as exc:
                raise ValueError(f"{item.path}: {exc}") from exc
            destination = images / f"{item.key}{item.image_path.suffix.lower()}"
            # Keep common file types in place, and encode embedded images as PNG.
            if item.image_path.is_file() and destination.suffix in (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff",
            ):
                link_image(item.image_path, destination)
            else:
                save_image(destination.with_suffix(".png"), image)
            write_labels(labels / f"{item.key}.txt", boxes)
            keys[split].append(item.key)
            hashes[item.key] = dhash(image)
            counts.update(box[0] for box in boxes)
            backgrounds += not boxes
        details[split] = {
            "images": len(members),
            "groups": sorted(group_lists[split]),
            "classes": {name: counts[index] for index, name in enumerate(names)},
            "backgrounds": backgrounds,
            "invalid_labels": 0,
        }
    write_data_yaml(output, names)
    (output / "dataset_info.json").write_text(json.dumps(info))
    report = {
        **info,
        "source": str(source),
        "splits": details,
        "group_overlap": {
            f"{a}/{b}": sorted(group_lists[a] & group_lists[b]) for a, b in combinations(SPLITS, 2)
        },
        "near_duplicate_hamming_max": 4,
        "near_duplicates": duplicate_audit(keys, hashes),
        "annotation_paths": {item.key: item.path.relative_to(source).as_posix() for item in annotations},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/raw/soldef_ai"))
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/soldef_yolo"))
    parser.add_argument(
        "--report", type=Path, default=Path("evaluation/reports/detection_soldef_data_audit.json")
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--group-regex", help="Capture a board ID from each annotation's relative path")
    args = parser.parse_args()
    report = prepare(args.source, args.output, args.report, args.seed, args.group_regex)
    logging.info("%s split audit written to %s", report["protocol"], args.report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
