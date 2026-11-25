"""GenICam integration point for a future Harvester/GenTL adapter."""

from __future__ import annotations

from pathlib import Path

from core.errors import CameraError
from core.models import Frame
from industrial.camera.base import CameraInfo, CameraSource, CameraState


class GenICamSource(CameraSource):
    """Reserve the camera port for a vendor GenTL producer and device selector."""

    def __init__(self, cti_path: str | Path | None = None, *, device_id: str | None = None) -> None:
        self.cti_path = Path(cti_path) if cti_path is not None else None
        self._info = CameraInfo(device_id or "genicam", "genicam", simulated=False)
        self._state = CameraState.CLOSED

    @property
    def info(self) -> CameraInfo:
        return self._info

    @property
    def state(self) -> CameraState:
        return self._state

    def open(self) -> None:
        self._state = CameraState.ERROR
        try:
            from harvesters.core import Harvester  # noqa: F401
        except (ImportError, OSError) as exc:
            raise CameraError(
                "GenICam requires the optional harvesters package and a vendor GenTL producer"
            ) from exc
        raise CameraError("GenICam adapter is a skeleton and has no hardware acquisition implementation")

    def grab(self, timeout_s: float = 2.0) -> Frame | None:
        raise CameraError("GenICam acquisition is unavailable")

    def close(self) -> None:
        self._state = CameraState.CLOSED
