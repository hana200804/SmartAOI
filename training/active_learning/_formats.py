"""Shared annotation and dataset formats for the active-learning commands."""

import json
from hashlib import file_digest
from pathlib import Path
from typing import Any

import yaml

from vision.preprocessing.image_io import load_image

# Match the image suffixes used by the YOLO dataset loader.
IMAGE_SUFFIXES = frozenset(
    (
        ".avif",
        ".bmp",
        ".dng",
        ".heic",
        ".heif",
        ".jp2",
        ".jpeg",
        ".jpg",
        ".mpo",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    )
)


def read_data_config(path: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a YOLO data YAML mapping")
    names = config.get("names")
    if isinstance(names, dict):
        if not all(type(key) is int for key in names) or set(names) != set(range(len(names))):
            raise ValueError(f"{path}: class IDs must be consecutive integers starting at zero")
        names = [names[index] for index in range(len(names))]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
        or config.get("nc", len(names)) != len(names)
    ):
        raise ValueError(f"{path}: expected unique class names in detector order")
    return config, tuple(names)


def image_size(path: Path) -> tuple[int, int]:
    height, width = load_image(path).shape[:2]
    return width, height


def sha256(path: Path) -> str:
    with path.open("rb") as image:
        return file_digest(image, "sha256").hexdigest()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
