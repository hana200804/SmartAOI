"""Camera / image-source port. Every source (file, folder, video, webcam, RTSP,
GenICam vendor SDK) implements this ABC so the pipeline never knows which
hardware is behind it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from core.models import Frame


class CameraState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    RECONNECTING = "RECONNECTING"
    ERROR = "ERROR"
    END_OF_STREAM = "END_OF_STREAM"


@dataclass
class CameraInfo:
    source_id: str
    kind: str  # "file" | "folder" | "video" | "webcam" | "rtsp" | "sim" | "genicam"
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    simulated: bool = True
    extra: dict = field(default_factory=dict)


class CameraSource(ABC):
    """Synchronous acquisition interface.

    * ``open`` raises ``core.errors.CameraError`` if the device cannot be opened.
    * ``grab(timeout_s)`` returns a Frame, or raises ``CameraTimeout`` /
      ``CameraError``; returns ``None`` only at end of a finite stream.
    * Implementations must be safe to ``close`` from another thread.
    """

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def grab(self, timeout_s: float = 2.0) -> Frame | None: ...

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def state(self) -> CameraState: ...

    @property
    @abstractmethod
    def info(self) -> CameraInfo: ...

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
