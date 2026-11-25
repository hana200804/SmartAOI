"""Unicode-safe, finite image sources."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from core.errors import CameraError, ImageInvalidError
from core.models import Frame
from industrial.camera.base import CameraInfo, CameraSource, CameraState

DEFAULT_PATTERN = "*.jpg|*.png|*.bmp"


def _image_paths(directory: Path, pattern: str = DEFAULT_PATTERN) -> list[Path]:
    return sorted(
        {
            path
            for glob in pattern.split("|")
            for path in directory.glob(glob, case_sensitive=False)
            if path.is_file()
        },
        key=lambda path: (path.name, path),
    )


def _read_image(path: Path) -> np.ndarray:
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        if encoded.size:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is not None:
                return image
    except (OSError, cv2.error) as exc:
        raise ImageInvalidError(f"Cannot read image: {path}") from exc
    raise ImageInvalidError(f"Empty or corrupt image: {path}")


class FileSource(CameraSource):
    """Read one image per open."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._info = CameraInfo(str(self.path), "file")
        self._lock = Lock()
        self._state = CameraState.CLOSED
        self._paths: list[Path] = []
        self._position = 0
        self._frame_id = 0
        self._loop = False

    @property
    def state(self) -> CameraState:
        with self._lock:
            return self._state

    @property
    def info(self) -> CameraInfo:
        return self._info

    def _scan(self) -> list[Path]:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        return [self.path]

    def open(self) -> None:
        with self._lock:
            if self._state == CameraState.OPEN:
                return
            try:
                self._paths = self._scan()
            except OSError as exc:
                self._state = CameraState.ERROR
                raise CameraError(f"Cannot open image source: {self.path}") from exc
            self._position = self._frame_id = 0
            self._state = CameraState.OPEN

    def _frame(self, path: Path, position: int, frame_id: int) -> Frame:
        return Frame(
            _read_image(path),
            frame_id,
            self.info.source_id,
            path=str(path),
            metadata={"simulated": True},
        )

    def grab(self, timeout_s: float = 2.0) -> Frame | None:
        with self._lock:
            if self._state == CameraState.END_OF_STREAM:
                return None
            if self._state != CameraState.OPEN:
                raise CameraError(f"Image source is closed or unavailable: {self.path}")
            if self._position == len(self._paths):
                if not self._loop:
                    self._state = CameraState.END_OF_STREAM
                    return None
                self._position = 0
            position, frame_id = self._position, self._frame_id
            path = self._paths[position]
            self._position += 1
            self._frame_id += 1
            return self._frame(path, position, frame_id)

    def close(self) -> None:
        with self._lock:
            self._state = CameraState.CLOSED


class FolderSource(FileSource):
    """Read matching images in filename or modification-time order."""

    def __init__(
        self, dir: str | Path, pattern: str = DEFAULT_PATTERN, loop: bool = False, sort: str = "name"
    ) -> None:
        super().__init__(dir)
        if sort not in {"name", "mtime"}:
            raise ValueError("sort must be 'name' or 'mtime'")
        self._info = CameraInfo(str(self.path), "folder")
        self._pattern = pattern
        self._loop = loop
        self._sort = sort

    def _scan(self) -> list[Path]:
        if not self.path.is_dir():
            raise FileNotFoundError(self.path)
        paths = _image_paths(self.path, self._pattern)
        if self._sort == "mtime":
            paths.sort(key=lambda path: path.stat().st_mtime_ns)
        return paths
