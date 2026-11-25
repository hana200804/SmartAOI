"""Threaded OpenCV video, webcam and RTSP acquisition."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from threading import Condition, Event, Thread

import cv2

from core.errors import CameraError, CameraTimeout
from core.models import Frame
from industrial.camera.base import CameraInfo, CameraSource, CameraState

logger = logging.getLogger(__name__)


class VideoSource(CameraSource):
    """Buffer one frame, preserving file order and keeping the latest live image."""

    def __init__(
        self,
        uri: str | Path | int,
        loop: bool = False,
        *,
        read_failure_threshold: int = 3,
        max_reconnect_attempts: int = 5,
        reconnect_initial_s: float = 0.1,
        reconnect_max_s: float = 2.0,
        open_timeout_s: float = 5.0,
    ) -> None:
        if read_failure_threshold < 1 or max_reconnect_attempts < 0:
            raise ValueError("Invalid video retry counts")
        if not 0 < reconnect_initial_s <= reconnect_max_s or not open_timeout_s > 0:
            raise ValueError("Invalid video timeout or reconnect backoff")
        self._uri = int(uri) if isinstance(uri, str) and uri.isdecimal() else uri
        if isinstance(self._uri, Path):
            self._uri = str(self._uri)
        kind = (
            "webcam"
            if isinstance(self._uri, int)
            else "rtsp"
            if self._uri.lower().startswith("rtsp://")
            else "video"
        )
        self._info = CameraInfo(str(self._uri) if kind != "rtsp" else "rtsp", kind, simulated=kind == "video")
        self._loop_file = loop
        self._threshold = read_failure_threshold
        self._attempts = max_reconnect_attempts
        self._initial = reconnect_initial_s
        self._max = reconnect_max_s
        self._open_timeout = open_timeout_s
        self._cv = Condition()
        self._frames: deque[Frame] = deque(maxlen=1)
        self._state = CameraState.CLOSED
        self._error: CameraError | None = None
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def state(self) -> CameraState:
        with self._cv:
            return self._state

    @property
    def info(self) -> CameraInfo:
        with self._cv:
            return self._info

    def open(self) -> None:
        with self._cv:
            if self._state in {CameraState.OPEN, CameraState.RECONNECTING}:
                return
            if self._thread is not None:
                raise CameraError("Previous video reader has not exited")
            self._frames.clear()
            self._error = None
            self._state = CameraState.CLOSED
            self._stop.clear()
            self._thread = Thread(target=self._read, name="camera-video", daemon=True)
            self._thread.start()
            if not self._cv.wait_for(
                lambda: self._state != CameraState.CLOSED or self._stop.is_set(), self._open_timeout
            ):
                self._stop.set()
                self._state = CameraState.ERROR
                self._cv.notify_all()
                raise CameraTimeout(f"Opening {self._info.kind} timed out")
            if self._stop.is_set():
                raise CameraError("Video source was closed while opening")
            if self._state == CameraState.ERROR:
                raise self._error or CameraError(f"Cannot open {self._info.kind} source")

    def grab(self, timeout_s: float = 2.0) -> Frame | None:
        with self._cv:
            if not self._cv.wait_for(
                lambda: bool(self._frames) or self._state not in {CameraState.OPEN, CameraState.RECONNECTING},
                timeout_s,
            ):
                raise CameraTimeout(f"No frame from {self._info.kind} before the deadline")
            if self._frames:
                frame = self._frames.popleft()
                self._cv.notify_all()
                return frame
            if self._state == CameraState.END_OF_STREAM:
                return None
            raise self._error or CameraError("Video source is closed")

    def close(self) -> None:
        with self._cv:
            self._stop.set()
            self._frames.clear()
            self._state = CameraState.CLOSED
            self._error = None
            self._cv.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=0.1)

    def _set_state(self, state: CameraState, error: CameraError | None = None) -> None:
        with self._cv:
            if not self._stop.is_set():
                if error is not None:
                    self._frames.clear()
                self._state, self._error = state, error
                self._cv.notify_all()

    def _capture(self) -> cv2.VideoCapture | None:
        if self._info.kind == "rtsp":
            timeout_ms = max(1, int(self._open_timeout * 1000))
            capture = cv2.VideoCapture(
                self._uri,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms],
            )
        else:
            capture = cv2.VideoCapture(self._uri)
        if capture.isOpened():
            return capture
        capture.release()
        return None

    def _read(self) -> None:
        capture = None
        terminal_state = CameraState.ERROR
        error = None
        try:
            capture = self._capture()
            if capture is None:
                raise CameraError(f"Cannot open {self._info.kind} source {self._info.source_id}")
            with self._cv:
                self._info.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
                self._info.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
                self._info.fps = capture.get(cv2.CAP_PROP_FPS) or None
            self._set_state(CameraState.OPEN)
            failures = frame_id = 0
            at_file_start = True
            retries, delay = 0, self._initial
            while not self._stop.is_set():
                with self._cv:
                    if self._info.simulated:
                        self._cv.wait_for(lambda: not self._frames or self._stop.is_set())
                if self._stop.is_set():
                    break

                if capture is None:
                    if retries >= self._attempts:
                        raise CameraError(f"{self._info.kind} reconnect attempts exhausted")
                    if self._stop.wait(delay):
                        break
                    retries += 1
                    delay = min(delay * 2, self._max)
                    try:
                        capture = self._capture()
                    except (OSError, cv2.error):
                        capture = None
                    if capture is None:
                        continue

                try:
                    ok, image = capture.read()
                except (OSError, cv2.error):
                    if self._info.simulated:
                        raise
                    ok, image = False, None
                if ok and image is not None and image.size:
                    failures = 0
                    retries, delay = 0, self._initial
                    at_file_start = False
                    with self._cv:
                        if not self._stop.is_set():
                            self._state = CameraState.OPEN
                            self._frames.append(
                                Frame(
                                    image,
                                    frame_id,
                                    self._info.source_id,
                                    path=str(self._uri) if self._info.simulated else None,
                                    metadata={"simulated": self._info.simulated},
                                )
                            )
                            self._cv.notify_all()
                    frame_id += 1
                    continue

                if self._info.simulated:
                    if at_file_start and frame_id:
                        raise CameraError("No frames after reopening the video file")
                    if not self._loop_file or frame_id == 0:
                        terminal_state = CameraState.END_OF_STREAM
                        return
                    capture.release()
                    capture = self._capture()
                    if capture is None:
                        raise CameraError("Cannot reopen the video file")
                    at_file_start = True
                    continue

                failures += 1
                with self._cv:
                    self._frames.clear()
                if failures < self._threshold:
                    self._stop.wait(0.01)
                    continue
                if retries == 0:
                    self._set_state(CameraState.RECONNECTING)
                    logger.warning("Camera connection interrupted (%s)", self._info.kind)
                capture.release()
                capture = None
                failures = 0
        except CameraError as exc:
            error = exc
        except (OSError, cv2.error) as exc:
            error = CameraError(f"{self._info.kind} capture failed: {exc}")
        finally:
            try:
                if capture is not None:
                    capture.release()
            finally:
                with self._cv:
                    self._thread = None
                    self._set_state(terminal_state, error)
