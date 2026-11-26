"""Validate corrected LabelMe annotations and append them to a new YOLO training split."""

import argparse
import json
import logging
import re
from errno import EEXIST, ENOTEMPTY
from pathlib import Path, PureWindowsPath
from shutil import copyfile, copytree, ignore_patterns
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from core.errors import SmartAOIError
from scripts.prepare_deeppcb_yolo import SPLITS, Label, normalize_box, write_labels
from scripts.prepare_soldef_yolo import shape_box
from training.active_learning._formats import IMAGE_SUFFIXES, image_size, read_data_config, sha256, write_json
from training.train_yolo import data_info

logger = logging.getLogger(__name__)


def _dataset_config(path: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    root = path.parent
    config, names = read_data_config(path)
    declared_root = config.pop("path", None)
    if declared_root is not None and (
        not isinstance(declared_root, str)
        or root not in ((root / declared_root).resolve(), Path(declared_root).resolve())
    ):
        raise ValueError(f"{path}: the dataset root must be the directory containing data.yaml")
    for split in SPLITS:
        value = config.get(split)
        relative = Path("images") / split
        if split == "test" and value in (None, ""):
            continue
        if (
            not isinstance(value, str)
            or (root / value).resolve() != (root / relative).resolve()
            or not (root / relative).is_dir()
        ):
            raise ValueError(f"{path}: {split} must point to an existing {relative} directory")
        config[split] = relative.as_posix()
    if data_info(path).get("input_mode", "test") != "test":
        raise ValueError(f"{path}: source inspections require a dataset using raw images")
    return config, names


def _export_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = manifest.get("inspections") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a SmartAOI export manifest")
    by_annotation = {}
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str)
            for key in ("labelme_path", "image_path", "image_sha256", "inspection_id")
        ):
            raise ValueError(f"{path}: invalid inspection entry")
        if row["labelme_path"] in by_annotation:
            raise ValueError(f"{path}: duplicate annotation {row['labelme_path']!r}")
        by_annotation[row["labelme_path"]] = row
    return by_annotation


def _annotation_image(annotation: Path, root: Path, data: dict[str, Any]) -> Path:
    name = data.get("imagePath")
    if not isinstance(name, str) or not name or PureWindowsPath(name).drive:
        raise ValueError("Expected a relative imagePath")
    relative = Path(PureWindowsPath(name).as_posix())
    image = (annotation.parent / relative).resolve()
    if relative.is_absolute() or not image.is_relative_to(root):
        raise ValueError("imagePath must refer to a file inside the labeling folder")
    if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
        raise ValueError(f"Missing or unsupported image {name!r}")
    return image


def _annotation_labels(data: dict[str, Any], snapshot: Path, class_ids: dict[str, int]) -> list[Label]:
    width, height = image_size(snapshot)
    for key, expected in (("imageWidth", width), ("imageHeight", height)):
        dimension = data.get(key)
        if dimension is not None and (type(dimension) is not int or dimension != expected):
            raise ValueError(f"{key} must match the image ({expected})")
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        raise ValueError("Expected a LabelMe shapes list")
    labels = []
    for shape in shapes:
        if not isinstance(shape, dict):
            raise ValueError("Expected a LabelMe shape mapping")
        name = shape.get("label")
        if not isinstance(name, str) or name not in class_ids:
            raise ValueError(f"Unknown detector class {name!r}")
        try:
            box = shape_box(shape)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid LabelMe points for {name!r}") from exc
        labels.append(normalize_box(class_ids[name], box, width, height))
    return labels


def _existing_images(staging: Path) -> dict[str, str]:
    seen = {}
    for directory in (
        "images/test",
        "negatives/test",
        "images/val",
        "negatives/val",
        "images/train",
        "negatives/train",
    ):
        for image in sorted((staging / directory).rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                seen.setdefault(sha256(image), image.relative_to(staging).as_posix())
    return seen


def _merge_annotations(
    source: Path, staging: Path, working: Path, class_ids: dict[str, int]
) -> dict[str, Any]:
    manifest_path = source / "manifest.json"
    manifest = _export_manifest(manifest_path)
    annotations = sorted(path for path in source.rglob("*.json") if path != manifest_path)
    if not annotations:
        raise ValueError(f"No LabelMe annotation files in {source}")
    seen = _existing_images(staging)
    labels_dir = staging / "labels" / "train"
    labels_dir.mkdir(parents=True, exist_ok=True)
    added, duplicates, pending = [], [], []
    for annotation in annotations:
        key = annotation.relative_to(source).as_posix()
        provenance = manifest.get(key, {})
        try:
            data = json.loads(annotation.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("Expected a LabelMe JSON mapping")
            flags = data.get("flags", {})
            if not isinstance(flags, dict):
                raise ValueError("Expected a LabelMe flags mapping")
            exported = bool(provenance) or data.get("smartaoi_machine_prelabel") is True
            if (exported or "reviewed" in flags) and flags.get("reviewed") is not True:
                pending.append(key)
                continue
            image = _annotation_image(annotation, source, data)
            snapshot = working / f"candidate{image.suffix.lower()}"
            copyfile(image, snapshot)
            digest = sha256(snapshot)
            image_path = image.relative_to(source).as_posix()
            if provenance and (
                image_path != provenance["image_path"] or digest != provenance["image_sha256"]
            ):
                raise ValueError("Image path or SHA-256 differs from the export manifest")
            labels = _annotation_labels(data, snapshot, class_ids)
            entry = {
                "annotation": key,
                "source_image": image_path,
                "image_sha256": digest,
                "inspection_id": provenance.get("inspection_id"),
                "simulated": provenance.get("simulated"),
            }
            if digest in seen:
                duplicates.append({**entry, "matches": seen[digest]})
                snapshot.unlink()
                continue
            stem = f"al_{digest}"
            dest = staging / "images" / "train" / (stem + snapshot.suffix)
            label = labels_dir / f"{stem}.txt"
            if dest.exists() or label.exists():
                raise ValueError(f"Existing training file uses generated name {stem}")
            snapshot.rename(dest)
            write_labels(label, labels)
            added_path = dest.relative_to(staging).as_posix()
            seen[digest] = added_path
            added.append(
                {
                    **entry,
                    "image": added_path,
                    "label": label.relative_to(staging).as_posix(),
                    "box_count": len(labels),
                    "negative": not labels,
                }
            )
        except (OSError, SmartAOIError, ValueError) as exc:
            raise ValueError(f"{annotation}: {exc}") from exc
    if not added and not duplicates:
        raise ValueError("No reviewed LabelMe annotations to merge")
    return {
        "added_count": len(added),
        "negative_count": sum(item["negative"] for item in added),
        "duplicate_count": len(duplicates),
        "pending_count": len(pending),
        "added": added,
        "duplicates": duplicates,
        "pending": pending,
    }


def merge_annotations(
    source: Path,
    data_yaml: Path,
    *,
    output_root: Path = Path("datasets/processed"),
    name: str | None = None,
) -> Path:
    """Create a versioned dataset from a local directory-based YOLO dataset."""
    source, data_yaml, output_root = source.resolve(), data_yaml.resolve(), output_root.resolve()
    base = data_yaml.parent
    if not source.is_dir():
        raise ValueError(f"Labeling folder does not exist: {source}")
    if output_root.is_relative_to(base):
        raise ValueError("Output root must be outside the base dataset")
    if name is None:
        name = re.sub(r"_al_[0-9]+$", "", base.name)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None:
        raise ValueError("Name must start with a letter or digit and contain only letters, digits, _, . or -")
    config, names = _dataset_config(data_yaml)
    class_ids = {class_name: index for index, class_name in enumerate(names)}
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-", dir=output_root) as temporary:
        working = Path(temporary)
        staging = working / "dataset"
        copytree(base, staging, ignore=ignore_patterns("*.cache"))
        summary = _merge_annotations(source, staging, working, class_ids)
        (staging / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        summary.update(base_data_yaml=str(data_yaml), class_names=list(names))
        version_pattern = re.compile(re.escape(name) + r"_al_([0-9]+)")
        versions = [
            int(match[1]) for path in output_root.iterdir() if (match := version_pattern.fullmatch(path.name))
        ]
        version = max(versions, default=0) + 1
        while True:
            output = output_root / f"{name}_al_{version}"
            if not output.exists() and not output.is_symlink():
                write_json(staging / "merge_summary.json", {**summary, "dataset_version": output.name})
                try:
                    staging.rename(output)
                except OSError as exc:
                    if exc.errno not in (EEXIST, ENOTEMPTY):
                        raise
                else:
                    return output
            version += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="Folder with LabelMe JSON and images")
    parser.add_argument("--base-data", required=True, type=Path, help="Existing YOLO data.yaml")
    parser.add_argument("--name", help="Dataset name, defaults to the base dataset directory name")
    parser.add_argument(
        "--output-root", type=Path, default=Path("datasets/processed"), help="Parent of versioned datasets"
    )
    args = parser.parse_args()
    try:
        output = merge_annotations(args.labels, args.base_data, output_root=args.output_root, name=args.name)
    except (OSError, SmartAOIError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    logger.info("Created %s. Merge summary: %s", output, output / "merge_summary.json")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
