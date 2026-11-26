"""Run camera acquisition away from the caller and bound the preview backlog."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from queue import Empty, Queue
from threading import Event, Lock, Thread, current_thread

import numpy as np

from core.errors import CameraError, CameraTimeout, ImageInvalidError
from core.models import Frame
from industrial.camera.base import CameraSource, CameraState

logger = logging.getLogger(__name__)


class _PreviewQueue(Queue[Frame]):
    def put_latest(self, frame: Frame) -> bool:
        with self.not_full:
            dropped = self._qsize() >= self.maxsize
            if dropped:
                self._get()
                self.unfinished_tasks -= 1
            self._put(frame)
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return dropped


class FrameGrabber:
    """Background acquisition with a drop-oldest queue and rolling statistics."""

    def __init__(
        self,
        source: CameraSource,
        maxsize: int = 4,
        fps_limit: float | None = None,
        *,
        grab_timeout_s: float = 0.1,
        stats_window: int = 120,
        reconnect_initial_s: float = 0.1,
        reconnect_max_s: float = 2.0,
        on_state: Callable[[CameraState], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        if maxsize < 1 or stats_window < 2 or not grab_timeout_s > 0:
            raise ValueError("Invalid grabber queue size, statistics window or timeout")
        if fps_limit is not None and not fps_limit > 0:
            raise ValueError("fps_limit must be positive")
        if not 0 < reconnect_initial_s <= reconnect_max_s:
            raise ValueError("Invalid camera reconnect backoff")
        self.source = source
        self.on_state, self.on_error = on_state, on_error
        self._frames = _PreviewQueue(maxsize)
        self._period = 1 / fps_limit if fps_limit is not None else 0.0
        self._timeout = grab_timeout_s
        self._initial, self._max = reconnect_initial_s, reconnect_max_s
        self._samples: deque[tuple[float, float]] = deque(maxlen=stats_window)
        self._drops = self._errors = 0
        self._state = CameraState.CLOSED
        self._stats_lock = Lock()
        self._lifecycle_lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._discard_frames()
            self._stop.clear()
            self._thread = Thread(target=self._run, name="camera-grabber", daemon=True)
            self._thread.start()

    def stop(self, join_timeout_s: float = 0.0) -> None:
        """Signal shutdown immediately; optionally wait for the worker to exit."""
        with self._lifecycle_lock:
            self._stop.set()
            thread = self._thread
        if thread is not None and thread is not current_thread() and join_timeout_s > 0:
            thread.join(join_timeout_s)

    def get(self, timeout: float | None = 0.0) -> Frame | None:
        if self._stop.is_set():
            return None
        try:
            frame = self._frames.get(timeout=timeout)
        except Empty:
            return None
        self._frames.task_done()
        return None if self._stop.is_set() else frame

    def snapshot_stats(self) -> dict[str, float | int | CameraState]:
        with self._stats_lock:
            samples = list(self._samples)
            drops, errors, state = self._drops, self._errors, self._state
        latencies = [ms for _, ms in samples]
        span = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0
        return {
            "fps_measured": (len(samples) - 1) / span if span > 0 else 0.0,
            "drops": drops,
            "errors": errors,
            "state": state,
            "latency_ms_mean": sum(latencies) / len(latencies) if latencies else 0.0,
            "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
        }

    def _set_state(self, state: CameraState) -> None:
        with self._stats_lock:
            if state == self._state:
                return
            self._state = state
        if self.on_state is not None:
            try:
                self.on_state(state)
            except Exception:
                logger.exception("Camera state callback failed")

    def _report_error(self, exc: Exception) -> None:
        with self._stats_lock:
            self._errors += 1
        self._discard_frames()
        if self.on_error is not None:
            try:
                self.on_error(exc)
            except Exception:
                logger.exception("Camera error callback failed")
        logger.debug("Camera acquisition error (simulated=%s): %s", self.source.info.simulated, exc)

    def _discard_frames(self) -> None:
        while True:
            try:
                self._frames.get_nowait()
            except Empty:
                return
            self._frames.task_done()

    def _publish(self, frame: Frame, started: float) -> None:
        now = time.monotonic()
        dropped = self._frames.put_latest(frame)
        with self._stats_lock:
            self._drops += int(dropped)
            self._samples.append((now, (now - started) * 1000))

    def _run(self) -> None:
        delay = self._initial
        terminal_state = CameraState.CLOSED
        try:
            while not self._stop.is_set():
                try:
                    self.source.open()
                    self._set_state(CameraState.OPEN)
                    while not self._stop.is_set():
                        started = time.monotonic()
                        try:
                            frame = self.source.grab(self._timeout)
                        except (CameraTimeout, ImageInvalidError) as exc:
                            state = self.source.state
                            self._report_error(exc)
                            self._set_state(state if state == CameraState.RECONNECTING else CameraState.ERROR)
                            self._stop.wait(self._period or 0.01)
                            continue
                        if frame is None:
                            terminal_state = CameraState.END_OF_STREAM
                            return
                        if self._stop.is_set():
                            return
                        delay = self._initial
                        self._set_state(CameraState.OPEN)
                        self._publish(frame, started)
                        self._stop.wait(max(0, self._period - (time.monotonic() - started)))
                except CameraError as exc:
                    self._report_error(exc)
                    self._set_state(CameraState.RECONNECTING)
                    self.source.close()
                    self._stop.wait(delay)
                    delay = min(delay * 2, self._max)
        except Exception as exc:
            terminal_state = CameraState.ERROR
            self._report_error(exc)
            logger.exception("Camera grabber stopped after an unexpected error")
        finally:
            try:
                self.source.close()
            finally:
                if self._stop.is_set():
                    self._discard_frames()
                self._set_state(terminal_state)
