"""Resolve and cache golden images by field of view."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from core.errors import ImageInvalidError
from vision.alignment.registration import AlignmentReference
from vision.preprocessing.image_io import load_image


def _load_reference(path: Path) -> AlignmentReference:
    image = load_image(path)
    image.setflags(write=False)
    return AlignmentReference(image)


class GoldenLibrary:
    def __init__(
        self, default_golden_path: str | Path | None = None, library_dir: str | Path | None = None
    ) -> None:
        self.default_golden_path = Path(default_golden_path) if default_golden_path is not None else None
        self.library_dir = Path(library_dir) if library_dir is not None else None
        self._load = lru_cache(maxsize=16)(_load_reference)

    def get(self, fov_id: str | None) -> np.ndarray:
        """Return a read-only golden image, using the default when the FOV is absent."""
        return self.get_reference(fov_id).image

    def get_reference(self, fov_id: str | None) -> AlignmentReference:
        """Return the cached reference and its lazily prepared alignment data."""
        if fov_id and self.library_dir is not None:
            if fov_id in (".", "..") or any(char in fov_id for char in ("/", "\\", "\0")):
                raise ImageInvalidError(f"Invalid golden FOV ID: {fov_id!r}")
            for extension in (".png", ".jpg", ".jpeg", ".bmp"):
                path = self.library_dir / f"{fov_id}{extension}"
                if path.is_file():
                    return self._load(path)
        if self.default_golden_path is not None:
            return self._load(self.default_golden_path)
        raise ImageInvalidError(f"No golden image configured for FOV {fov_id!r}")
