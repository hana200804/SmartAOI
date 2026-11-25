"""Download a bounded SolDef_AI ZIP from Kaggle and unpack it safely."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

DATASET = "mauriziocalabrese/soldef-ai-pcb-dataset-for-defect-detection"
MAX_ARCHIVE = 1_200_000_000
MIN_FREE = 3_500_000_000


def credentials() -> tuple[str, str] | None:
    username, key = os.getenv("KAGGLE_USERNAME"), os.getenv("KAGGLE_KEY")
    if username and key:
        return username, key
    settings = Path(os.getenv("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if settings.is_file():
        config = json.loads(settings.read_text())
        return config["username"], config["key"]
    return None


def download(destination: Path, slug: str = DATASET) -> None:
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    with TemporaryDirectory(dir=destination.parent) as temporary:
        root = Path(temporary)
        archive = root / "dataset.zip"
        with requests.get(url, auth=credentials(), stream=True, timeout=(15, 60)) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Kaggle returned HTTP {response.status_code} for {slug}")
            raw_length = response.headers.get("Content-Length") or response.headers.get(
                "x-goog-stored-content-length"
            )
            available = shutil.disk_usage(root).free - MIN_FREE
            if raw_length is None or not 0 < int(raw_length) <= min(MAX_ARCHIVE, available):
                raise RuntimeError("ZIP size is unknown or exceeds the archive/disk limit")
            if "text/" in response.headers.get("Content-Type", "").lower():
                raise RuntimeError("Kaggle returned a text page instead of a ZIP")
            with archive.open("wb") as target:
                remaining = int(raw_length)
                for chunk in response.iter_content(chunk_size=1 << 20):
                    remaining -= len(chunk)
                    if remaining < 0 or shutil.disk_usage(root).free - len(chunk) < MIN_FREE:
                        raise RuntimeError("Kaggle exceeded the declared archive size or the disk limit")
                    target.write(chunk)
        extracted = root / "data"
        extracted.mkdir()
        with ZipFile(archive) as opened:
            members = opened.infolist()
            if sum(member.file_size for member in members) + MIN_FREE > shutil.disk_usage(root).free:
                raise RuntimeError("Extracted dataset would exceed the disk limit")
            for member in members:
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                    raise ValueError("Unsafe path in Kaggle ZIP")
                if member.file_size + MIN_FREE > shutil.disk_usage(root).free:
                    raise RuntimeError("Insufficient disk space during extraction")
                opened.extract(member, extracted)
        extracted.rename(destination)
    logging.info("Extracted %s to %s", slug, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/raw/soldef_ai"))
    parser.add_argument("--dataset", default=DATASET)
    args = parser.parse_args()
    download(args.output, args.dataset)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
