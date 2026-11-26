"""FrameGrabber preview scheduling and recovery tests."""

from __future__ import annotations

import time
from threading import Event

import numpy as np
import pytest

from core.errors import CameraError
from core.models import Frame
from industrial.camera.base import CameraInfo, CameraSource, CameraState
from industrial.camera.grabber import FrameGrabber


class _Source(CameraSource):
    def __init__(self, count: int | None = None, fail_on_first_open: bool = False) -> None:
        self.count = count
        self.fail_on_first_open = fail_on_first_open
        self.opens = 0
        self.frames = 0
        self.closed = Event()
        self._state = CameraState.CLOSED

    @property
    def state(self) -> CameraState:
        return self._state

    @property
    def info(self) -> CameraInfo:
        return CameraInfo("test", "sim")

    def open(self) -> None:
        self.opens += 1
        self.closed.clear()
        self._state = CameraState.OPEN

    def close(self) -> None:
        self._state = CameraState.CLOSED
        self.closed.set()

    def grab(self, timeout_s: float = 2.0) -> Frame | None:
        if self.fail_on_first_open and self.opens == 1:
            raise CameraError("SIMULATED disconnect")
        if self.frames == self.count:
            self._state = CameraState.END_OF_STREAM
            return None
        frame = Frame(np.zeros((4, 4, 3), np.uint8), self.frames, self.info.source_id)
        self.frames += 1
        return frame


def test_frame_grabber_drops_oldest_and_preserves_final_frames() -> None:
    eos = Event()

    def on_state(state: CameraState) -> None:
        if state == CameraState.END_OF_STREAM:
            eos.set()

    source = _Source(count=8)
    grabber = FrameGrabber(source, maxsize=2, on_state=on_state)
    grabber.start()
    try:
        assert eos.wait(1)
        assert [grabber.get().frame_id, grabber.get().frame_id] == [6, 7]
        assert grabber.get() is None
        stats = grabber.snapshot_stats()
        assert stats["drops"] == 6
        assert stats["errors"] == 0
        assert stats["state"] == CameraState.END_OF_STREAM
        assert stats["fps_measured"] > 0
        assert stats["latency_ms_mean"] > 0
        assert stats["latency_ms_p95"] > 0
    finally:
        grabber.stop(join_timeout_s=1)
    assert source.closed.is_set()


def test_frame_grabber_limits_fps_reopens_and_joins() -> None:
    source = _Source(fail_on_first_open=True)
    states, errors = [], []
    grabber = FrameGrabber(
        source,
        fps_limit=20,
        reconnect_initial_s=0.005,
        on_state=states.append,
        on_error=errors.append,
    )
    grabber.start()
    try:
        for _ in range(6):
            assert grabber.get(timeout=1) is not None
        assert CameraState.RECONNECTING in states
        assert source.opens == 2
        assert len(errors) == grabber.snapshot_stats()["errors"] == 1
        assert isinstance(errors[0], CameraError)
        limit = time.monotonic() + 0.2
        while grabber.snapshot_stats()["fps_measured"] == 0 and time.monotonic() < limit:
            time.sleep(0.005)
        assert grabber.snapshot_stats()["fps_measured"] == pytest.approx(20, abs=5)
    finally:
        grabber.stop(join_timeout_s=1)
    assert source.closed.is_set()
    assert grabber.snapshot_stats()["state"] == CameraState.CLOSED
    assert grabber.get() is None
