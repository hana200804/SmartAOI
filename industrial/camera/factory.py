"""Construct adapters from a camera kind and its options."""

from __future__ import annotations

from typing import Any

from industrial.camera.base import CameraSource
from industrial.camera.file_source import FileSource, FolderSource
from industrial.camera.genicam_adapter import GenICamSource
from industrial.camera.sim_source import DatasetConveyorSource
from industrial.camera.video_source import VideoSource


def create_source(kind: str, **kwargs: Any) -> CameraSource:
    """Dispatch options to the corresponding camera source constructor."""
    sources = {
        "file": FileSource,
        "folder": FolderSource,
        "video": VideoSource,
        "webcam": VideoSource,
        "rtsp": VideoSource,
        "sim": DatasetConveyorSource,
        "genicam": GenICamSource,
    }
    try:
        source = sources[kind]
    except KeyError:
        raise ValueError(f"Unknown camera kind: {kind!r}") from None
    camera = source(**kwargs)
    if kind in {"video", "webcam", "rtsp"} and camera.info.kind != kind:
        raise ValueError(f"Invalid URI for camera kind {kind!r}")
    return camera
