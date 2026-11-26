"""Convert DeepPCB image pairs and audit both split protocols."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate, combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision.detection.classes import DEEPPCB_CLASSES, make_composite
from vision.preprocessing.image_io import load_image, save_image

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    key: str
    group: str
    test: Path
    template: Path
    labels: Path


Label = tuple[int, float, float, float, float]


def read_index(root: Path, name: str) -> list[Sample]:
    samples = []
    for line in (root / f"{name}.txt").read_text().splitlines():
        if line.strip():
            image_name, label_name = line.split()
            image = root / image_name
            group = Path(image_name).parts[0]
            samples.append(
                Sample(
                    f"{group}_{image.stem}",
                    group,
                    image.with_name(f"{image.stem}_test.jpg"),
                    image.with_name(f"{image.stem}_temp.jpg"),
                    root / label_name,
                )
            )
    return samples


def normalize_box(class_id: int, box: tuple[float, float, float, float], width: int, height: int) -> Label:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid box {box} in {width}x{height}")
    return class_id, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height


def read_labels(path: Path, width: int, height: int) -> list[Label]:
    labels = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            x1, y1, x2, y2, kind = map(int, re.split(r"[\s,]+", line.strip()))
            if not 1 <= kind <= len(DEEPPCB_CLASSES):
                raise ValueError(f"Invalid class {kind}")
            labels.append(normalize_box(kind - 1, (x1, y1, x2, y2), width, height))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return labels


def select_groups(groups: list[str], fraction: float, seed: int) -> set[str]:
    """Select whole groups close to the requested sample count."""
    counts = Counter(groups)
    ordered = sorted(counts)
    if len(ordered) < 2:
        raise ValueError("At least two independent groups are required")
    random.Random(seed).shuffle(ordered)
    target = len(groups) * fraction
    # Find the closest size for small board collections; use seeded prefixes for many groups.
    if len(ordered) <= 15:
        candidates = (choice for size in range(1, len(ordered)) for choice in combinations(ordered, size))
    else:
        sizes = enumerate(accumulate(counts[group] for group in ordered[:-1]), 1)
        return set(ordered[: min(sizes, key=lambda entry: abs(entry[1] - target))[0]])
    return set(min(candidates, key=lambda choice: abs(sum(counts[group] for group in choice) - target)))


def split_samples(
    trainval: list[Sample], author_test: list[Sample], protocol: str, seed: int
) -> dict[str, list[Sample]]:
    if protocol == "group_holdout":
        all_samples = trainval + author_test
        test_groups = select_groups([sample.group for sample in all_samples], 0.20, seed)
        trainval = [sample for sample in all_samples if sample.group not in test_groups]
        author_test = [sample for sample in all_samples if sample.group in test_groups]
    elif protocol != "official":
        raise ValueError(f"Unknown split protocol {protocol!r}")
    val_groups = select_groups([sample.group for sample in trainval], 0.10, seed)
    return {
        "train": [sample for sample in trainval if sample.group not in val_groups],
        "val": [sample for sample in trainval if sample.group in val_groups],
        "test": author_test,
    }


def dhash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumbnail = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(thumbnail[:, 1:] > thumbnail[:, :-1]).tobytes(), "big")


def duplicate_audit(splits: dict[str, list[str]], hashes: dict[str, int]) -> dict:
    report = {}
    for first, second in combinations(splits, 2):
        left, right = splits[first], splits[second]
        right_hashes = np.array([hashes[key] for key in right], dtype=np.uint64)
        pairs = []
        for key in left:
            differences = (np.uint64(hashes[key]) ^ right_hashes).view(np.uint8).reshape(-1, 8)
            distances = np.unpackbits(differences, axis=1).sum(axis=1)
            pairs.extend((key, right[i], int(distances[i])) for i in np.flatnonzero(distances <= 4))
        report[f"{first}/{second}"] = {"count": len(pairs), "pairs": pairs}
    return report


def link_image(source: Path, destination: Path) -> None:
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    destination.symlink_to(os.path.relpath(source.resolve(), destination.parent.resolve()))


def write_labels(destination: Path, labels: list[Label]) -> None:
    destination.write_text(
        "".join(
            f"{kind} " + " ".join(f"{value:.9f}" for value in coordinates) + "\n"
            for kind, *coordinates in labels
        )
    )


def write_data_yaml(destination: Path, names: tuple[str, ...]) -> None:
    (destination / "data.yaml").write_text(
        yaml.safe_dump(
            {**{split: f"images/{split}" for split in SPLITS}, "names": list(names)}, sort_keys=False
        )
    )


def prepare(source: Path, output: Path, report_path: Path, mode: str = "test", seed: int = 1234) -> dict:
    """Prepare and validate both protocols. Reject invalid ground truth."""
    if mode not in ("test", "composite"):
        raise ValueError(f"Unknown input mode {mode!r}")
    trainval, author_test = read_index(source, "trainval"), read_index(source, "test")
    samples = trainval + author_test
    if len({sample.key for sample in samples}) != len(samples):
        raise ValueError("Duplicate image identities in source indices")
    report = {
        "source": str(source),
        "input_mode": mode,
        "seed": seed,
        "near_duplicate_hamming_max": 4,
        "protocols": {},
    }
    # Cache only metadata to avoid retaining the decoded dataset in memory.
    hashes, annotation = {}, {}
    for sample in samples:
        image, template = load_image(sample.test), load_image(sample.template)
        if image.shape != template.shape:
            raise ValueError(f"Template dimensions differ for {sample.key}")
        hashes[sample.key] = dhash(image)
        annotation[sample.key] = read_labels(sample.labels, image.shape[1], image.shape[0])
    for protocol in ("official", "group_holdout"):
        destination = output / protocol
        info_path = destination / "dataset_info.json"
        info = {"protocol": protocol, "input_mode": mode, "seed": seed}
        if info_path.is_file():
            previous = json.loads(info_path.read_text())
            if any(info[key] != value for key, value in previous.items()):
                raise ValueError(
                    f"Different dataset settings in {destination}. Choose a new output directory."
                )
        split_groups = split_samples(trainval, author_test, protocol, seed)
        details = {}
        for split, members in split_groups.items():
            images, labels, negatives, raw_test = (
                destination / folder / split for folder in ("images", "labels", "negatives", "raw_test")
            )
            for path in (images, labels, negatives, *((raw_test,) if mode == "composite" else ())):
                path.mkdir(parents=True, exist_ok=True)
            expected = {sample.key for sample in members}
            if any(path.stem not in expected for path in images.iterdir()):
                raise ValueError(f"Stale dataset files in {images}. Prepare into a new output directory.")
            class_counts: Counter[int] = Counter()
            for sample in members:
                link_image(sample.template, negatives / f"{sample.key}.jpg")
                if mode == "test":
                    link_image(sample.test, images / f"{sample.key}.jpg")
                else:
                    link_image(sample.test, raw_test / f"{sample.key}.jpg")
                    save_image(
                        images / f"{sample.key}.png",
                        make_composite(load_image(sample.test), load_image(sample.template)),
                    )
                boxes = annotation[sample.key]
                class_counts.update(box[0] for box in boxes)
                write_labels(labels / f"{sample.key}.txt", boxes)
            details[split] = {
                "images": len(members),
                "negative_templates": len(members),
                "groups": sorted({sample.group for sample in members}),
                "classes": {name: class_counts[index] for index, name in enumerate(DEEPPCB_CLASSES)},
                "invalid_labels": 0,
            }
        write_data_yaml(destination, DEEPPCB_CLASSES)
        info_path.write_text(json.dumps(info))
        report["protocols"][protocol] = {
            "splits": details,
            "group_overlap": {
                f"{a}/{b}": sorted(set(details[a]["groups"]) & set(details[b]["groups"]))
                for a, b in combinations(SPLITS, 2)
            },
            "near_duplicates": duplicate_audit(
                {split: [sample.key for sample in members] for split, members in split_groups.items()}, hashes
            ),
        }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/raw/deeppcb/PCBData"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--mode", choices=("test", "composite"), default="test")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    suffix = "_composite" if args.mode == "composite" else ""
    output = args.output or Path(f"datasets/processed/deeppcb_yolo{suffix}")
    path = args.report or Path(f"evaluation/reports/deeppcb_data_audit{suffix}.json")
    report = prepare(args.source, output, path, args.mode, args.seed)
    for name, content in report["protocols"].items():
        logging.info("%s %s", name, content["splits"])
    logging.info("Audit written to %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
