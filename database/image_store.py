"""Save inspection images and purge expired UTC date directories."""

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

_IMAGE_FILES = ("raw.png", "result.png")
_INSPECTION_ID = re.compile(r"[A-Za-z0-9_-]+")


class ImageStore:
    def __init__(self, base_dir: Path) -> None:
        self.images_dir = base_dir / "images"

    def save(
        self, inspection_id: str, raw: np.ndarray | None, annotated: np.ndarray | None, when: datetime
    ) -> tuple[str | None, str | None]:
        if _INSPECTION_ID.fullmatch(inspection_id) is None:
            raise ValueError(f"Invalid inspection ID: {inspection_id!r}")
        if raw is None and annotated is None:
            return None, None

        day = self.images_dir / when.astimezone(UTC).strftime("%Y%m%d")
        directory = day / inspection_id
        day.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            raise FileExistsError(directory)
        with TemporaryDirectory(dir=day) as tmp:
            staging = Path(tmp) / inspection_id
            staging.mkdir()
            for name, image in zip(_IMAGE_FILES, (raw, annotated), strict=True):
                if image is not None:
                    try:
                        ok, encoded = cv2.imencode(".png", image)
                    except cv2.error as exc:
                        raise OSError(f"Could not encode inspection image {name}") from exc
                    if not ok:
                        raise OSError(f"Could not encode inspection image {name}")
                    encoded.tofile(staging / name)
            staging.rename(directory)
        return (
            str(directory / "raw.png") if raw is not None else None,
            str(directory / "result.png") if annotated is not None else None,
        )

    def purge_older_than(self, days: int) -> int:
        if days < 0:
            raise ValueError("Image retention days must be non-negative")
        cutoff = datetime.now(UTC).date() - timedelta(days=days)
        if not self.images_dir.exists():
            return 0
        removed = 0
        for directory in self.images_dir.iterdir():
            if (
                directory.is_symlink()
                or not directory.is_dir()
                or not re.fullmatch(r"[0-9]{8}", directory.name)
            ):
                continue
            try:
                day = datetime.strptime(directory.name, "%Y%m%d").date()
            except ValueError:
                continue
            if day >= cutoff:
                continue
            for inspection in directory.iterdir():
                if (
                    inspection.is_symlink()
                    or not inspection.is_dir()
                    or not _INSPECTION_ID.fullmatch(inspection.name)
                ):
                    continue
                for filename in _IMAGE_FILES:
                    path = inspection / filename
                    if path.is_file():
                        path.unlink()
                        removed += 1
                if next(inspection.iterdir(), None) is None:
                    inspection.rmdir()
            if next(directory.iterdir(), None) is None:
                directory.rmdir()
        return removed
