"""Stream and verify the PCB subsets of the official VisA archive."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tarfile
import tempfile
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
CLASSES = ("pcb1", "pcb2", "pcb3", "pcb4")
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "datasets/raw/visa"
SPLIT_CSV = "split_csv/1cls.csv"
SPLIT_FILES = (SPLIT_CSV, "split_csv/2cls_fewshot.csv", "split_csv/2cls_highshot.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def safe_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe VisA path: {name!r}")
    return path


def verify(root: Path) -> tuple[bool, list[tuple[str, int, int, int, int]]]:
    if not (root / SPLIT_CSV).is_file():
        return False, []
    expected: Counter[str] = Counter()
    masks: Counter[str] = Counter()
    present_masks: Counter[str] = Counter()
    missing_images: Counter[str] = Counter()
    with (root / SPLIT_CSV).open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            board = row["object"]
            if board not in CLASSES:
                continue
            expected[board] += 1
            image = root / safe_path(row["image"])
            missing_images[board] += not image.is_file() or image.stat().st_size == 0
            if row["mask"]:
                masks[board] += 1
                mask = root / safe_path(row["mask"])
                present_masks[board] += mask.is_file() and mask.stat().st_size > 0

    rows = []
    for board in CLASSES:
        actual_images = sum(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0
            for p in (root / board / "Data/Images").rglob("*")
        )
        rows.append((board, expected[board], actual_images, masks[board], present_masks[board]))
    complete = all(
        (root / path).is_file() and (root / path).stat().st_size > 0 for path in SPLIT_FILES
    ) and all(
        expected_images > 0
        and expected_images == actual_images
        and expected_masks == actual_masks
        and missing_images[board] == 0
        for board, expected_images, actual_images, expected_masks, actual_masks in rows
    )
    return complete, rows


def extract(root: Path) -> None:
    with urlopen(URL, timeout=30) as response, tarfile.open(fileobj=response, mode="r|") as archive:
        for member in archive:
            relative = safe_path(member.name)
            if not relative.parts:
                continue
            top = relative.parts[0]
            top_doc = len(relative.parts) == 1 and relative.stem.upper() in {"LICENSE", "README"}
            if top not in (*CLASSES, "split_csv") and not top_doc:
                continue
            target = root / relative
            if target.resolve() != target or not target.is_relative_to(root):
                raise ValueError(f"Unsafe extraction target: {target}")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member: {member.name!r}")
            if target.is_file() and target.stat().st_size == member.size:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise tarfile.ReadError(f"Unreadable archive member: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source, tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                pending = Path(temporary.name)
                try:
                    shutil.copyfileobj(source, temporary)
                    temporary.flush()
                    pending.replace(target)
                finally:
                    pending.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    complete, rows = verify(root)
    if not complete:
        for attempt in range(3):
            try:
                extract(root)
                complete, rows = verify(root)
                if not complete:
                    raise tarfile.ReadError("VisA PCB extraction does not match the official CSV")
                break
            except (OSError, HTTPException, tarfile.ReadError) as error:
                print(f"VisA attempt {attempt + 1}/3 failed: {error}", file=sys.stderr, flush=True)
                if attempt == 2:
                    return 1
                time.sleep(2**attempt)
    print(f"{'Class':<8} {'Images CSV':>12} {'Images disk':>12} {'Masks CSV':>12} {'Masks disk':>12}")
    for board, *counts in rows:
        print(f"{board:<8} " + " ".join(f"{count:>12}" for count in counts))
    if not complete:
        print("VisA PCB extraction does not match the official CSV.", file=sys.stderr)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
