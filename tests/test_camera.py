"""Contract tests for simulated and threaded camera sources."""

from __future__ import annotations

import os
import subprocess
import sys
from base64 import b64encode
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from time import sleep

import cv2
import numpy as np
import pytest

from core.errors import CameraError, CameraTimeout, ImageInvalidError
from industrial.camera import video_source
from industrial.camera.base import CameraState
from industrial.camera.factory import create_source
from industrial.camera.file_source import FileSource, FolderSource
from industrial.camera.sim_source import DatasetConveyorSource, SimItem, items_from_deeppcb, items_from_folder
from industrial.camera.video_source import VideoSource
from tests.conftest import DEEPPCB_DIR, deeppcb_available


def _image(path: Path, level: int = 50) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), np.full((24, 32, 3), level, np.uint8))
    assert ok
    encoded.tofile(path)


def test_file_and_ordered_folder(tmp_path: Path) -> None:
    for name in ("c ảnh.png", "a.BMP", "b.jpg"):
        _image(tmp_path / name)
    (tmp_path / "ignore.txt").write_text("no image")
    with FileSource(tmp_path / "c ảnh.png") as source:
        frame = source.grab()
        assert frame is not None
        assert frame.image.dtype == np.uint8
        assert frame.image.shape == (24, 32, 3)
        assert source.info.simulated and frame.metadata["simulated"]
        assert source.grab() is None
        assert source.state == CameraState.END_OF_STREAM
    assert source.state == CameraState.CLOSED

    with FolderSource(tmp_path) as source:
        for name in ("a.BMP", "b.jpg", "c ảnh.png"):
            frame = source.grab()
            assert frame and frame.path and Path(frame.path).name == name
        assert source.grab() is None
        assert source.state == CameraState.END_OF_STREAM

    with FolderSource(tmp_path, pattern="*.jpg|*.bmp", loop=True) as source:
        frames = [source.grab() for _ in range(4)]
        assert [(frame.frame_id, Path(frame.path).name) for frame in frames] == [
            (0, "a.BMP"),
            (1, "b.jpg"),
            (2, "a.BMP"),
            (3, "b.jpg"),
        ]


def test_corrupt_frame_can_be_followed_by_a_valid_frame(tmp_path: Path) -> None:
    (tmp_path / "1.jpg").write_bytes(b"corrupt image")
    _image(tmp_path / "2.png")
    with FolderSource(tmp_path) as source:
        with pytest.raises(ImageInvalidError):
            source.grab()
        assert source.state == CameraState.OPEN
        assert source.grab().frame_id == 1
        assert source.grab() is None
    with pytest.raises(CameraError):
        FileSource(tmp_path / "missing.jpg").open()
    with FolderSource(tmp_path, pattern="*.bmp") as source:
        assert source.grab() is None and source.state == CameraState.END_OF_STREAM


def test_video_file_then_eof_or_loop(tmp_path: Path) -> None:
    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    try:
        for level in (30, 80, 130):
            writer.write(np.full((24, 32, 3), level, np.uint8))
    finally:
        writer.release()

    with VideoSource(path) as source:
        frames = [source.grab() for _ in range(3)]
        assert [float(frame.image.mean()) for frame in frames] == pytest.approx([30, 80, 130], abs=3)
        assert [frame.frame_id for frame in frames] == [0, 1, 2]
        assert source.info.kind == "video" and source.info.simulated
        assert source.grab() is None
        assert source.state == CameraState.END_OF_STREAM
    with VideoSource(path, loop=True) as source:
        assert [float(source.grab().image.mean()) for _ in range(4)] == pytest.approx(
            [30, 80, 130, 30], abs=3
        )
    with create_source("video", uri=path.as_uri()) as source:
        assert source.info.simulated and source.grab().path == str(path)


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("rtsp://user:secret@host:554/stream", "rtsp://***@host:554/stream"),
        ("rtsps://user@host/stream", "rtsps://***@host/stream"),
        ("http://user:secret@[::1]:8080/x", "http://***@[::1]:8080/x"),
        ("https://[::1]/stream", "https://[::1]/stream"),
        ("rtsp://host/stream?token=sensitive#fragment", "rtsp://host/stream"),
        ("rtsps://user:secret@host/x?auth=sensitive", "rtsps://***@host/x"),
        ("/videos/user@local.avi", "/videos/user@local.avi"),
    ],
)
def test_redact_uri(uri: str, expected: str) -> None:
    assert video_source.redact_uri(uri) == expected


def test_bad_rtsp_does_not_expose_credentials(capfd: pytest.CaptureFixture[str]) -> None:
    source = VideoSource("rtsp://user:secret@127.0.0.1:1/x", open_timeout_s=0.4)
    try:
        with pytest.raises(CameraError) as error:
            source.open()
        assert "secret" not in str(error.value)
        assert "secret" not in repr(source.info)
        assert "secret" not in capfd.readouterr().err
    finally:
        source.close()


def test_opencv_debug_logs_do_not_expose_credentials() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from industrial.camera.video_source import VideoSource; "
            "VideoSource('rtsp://127.0.0.1:1/x?token=secret#secret').open()",
        ],
        env={**os.environ, "OPENCV_VIDEOIO_DEBUG": "1", "OPENCV_LOG_LEVEL": "DEBUG"},
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )
    assert result.returncode != 0 and "CameraError" in result.stderr
    assert "secret" not in result.stderr + result.stdout


def test_backend_error_message_does_not_expose_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    uri = "rtsp://user:secret@127.0.0.1:1/x"

    def failed_capture(*_: object) -> None:
        raise cv2.error(f"Cannot connect to {uri}")

    monkeypatch.setattr(video_source, "PrivateVideoCapture", failed_capture)
    with pytest.raises(CameraError) as error:
        VideoSource(uri).open()
    assert "secret" not in str(error.value)
    assert error.value.__cause__ is None


def test_query_credentials_are_private(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw_uri = "rtsp://127.0.0.1:1/x?token=private-value#private-fragment"
    capture = _Capture()
    calls = []

    def open_private(uri: str, _: int) -> _Capture:
        calls.append(uri)
        return capture

    monkeypatch.setattr(video_source, "PrivateVideoCapture", open_private)
    source = VideoSource(raw_uri, max_reconnect_attempts=0, read_failure_threshold=1)
    with source, pytest.raises(CameraError) as error:
        source.grab()
    assert calls == [raw_uri]
    assert source.info.source_id == "rtsp://127.0.0.1:1/x"
    assert "Camera connection interrupted" in caplog.text
    assert all("private-" not in value for value in [repr(source.info), str(error.value), caplog.text])


@pytest.mark.parametrize("uri", ["http://host/stream", "rtsps://host/x", "custom://host/x", 0])
def test_video_factory_rejects_live_sources(uri: str | int) -> None:
    with pytest.raises(ValueError, match="video"):
        create_source("video", uri=uri)


class _Capture:
    def __init__(
        self, *, opened: bool = True, valid: bool = False, release_read: Event | None = None
    ) -> None:
        self.opened = opened
        self.valid = valid
        self.release_read = release_read
        self.entered_read = Event()
        self.released = Event()
        self.reads = 0

    def isOpened(self) -> bool:
        return self.opened

    def get(self, property_id: int) -> float:
        return 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.reads += 1
        self.entered_read.set()
        if self.release_read is not None:
            self.release_read.wait(1)
        sleep(0.002)
        return (True, np.zeros((4, 4, 3), dtype=np.uint8)) if self.valid else (False, None)

    def release(self) -> None:
        self.released.set()

    def interrupt(self) -> None:
        if self.release_read is not None:
            self.release_read.set()


def test_network_video_is_live_and_keeps_raw_uri_in_capture_only() -> None:
    ok, encoded = cv2.imencode(".jpg", np.full((24, 32, 3), 80, np.uint8))
    assert ok
    payload = encoded.tobytes()
    part = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(payload)}\r\n\r\n".encode("ascii")
    stop_stream = Event()

    class Stream(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.headers.get("Authorization") != "Basic " + b64encode(b"user:secret").decode("ascii"):
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="camera"')
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                while not stop_stream.wait(0.02):
                    self.wfile.write(part + payload + b"\r\n")

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Stream) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        address = f"127.0.0.1:{server.server_port}"
        try:
            with create_source("rtsp", uri=f"http://user:secret@{address}/stream") as source:
                frame = source.grab()
                assert frame is not None and not frame.metadata["simulated"]
                assert float(frame.image.mean()) == pytest.approx(80, abs=3)
                assert not source.info.simulated
                assert frame.source_id == source.info.source_id == f"http://***@{address}/stream"
                assert frame.path is None
        finally:
            stop_stream.set()
            server.shutdown()
            thread.join()


def test_video_grab_timeout_is_independent_of_slow_native_read(monkeypatch: pytest.MonkeyPatch) -> None:
    unblock = Event()
    capture = _Capture(valid=True, release_read=unblock)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    with VideoSource("0") as source:
        try:
            assert capture.entered_read.wait(1)
            with pytest.raises(CameraTimeout):
                source.grab(0.02)
            assert not unblock.is_set()
        finally:
            unblock.set()
        frame = source.grab()
        assert frame and not frame.metadata["simulated"]
        assert source.info.kind == "webcam" and not source.info.simulated
    assert capture.released.is_set()


@pytest.mark.parametrize("recovers", [True, False])
def test_live_video_reconnects_after_consecutive_read_failures(
    monkeypatch: pytest.MonkeyPatch, recovers: bool
) -> None:
    unblock = Event()
    retry_started = Event()
    continue_retry = Event()
    original = _Capture(release_read=unblock)
    failed_open = _Capture(opened=False)
    final_open = _Capture(valid=recovers)
    captures = iter([original, failed_open, final_open])

    def new_capture(*_: object) -> _Capture:
        capture = next(captures)
        if capture is failed_open:
            retry_started.set()
            continue_retry.wait(1)
        return capture

    monkeypatch.setattr(video_source, "PrivateVideoCapture", new_capture)
    with VideoSource(
        "rtsp://camera/stream",
        read_failure_threshold=2,
        max_reconnect_attempts=2,
        reconnect_initial_s=0.01,
        reconnect_max_s=0.02,
    ) as source:
        assert original.entered_read.wait(1)
        unblock.set()
        try:
            assert retry_started.wait(1)
            with pytest.raises(CameraTimeout):
                source.grab(0.02)
            assert source.state == CameraState.RECONNECTING
            assert original.reads == 2 and original.released.is_set()
            assert source.info.kind == "rtsp" and not source.info.simulated
        finally:
            continue_retry.set()
        if recovers:
            assert source.grab(0.7) is not None
            assert source.state == CameraState.OPEN
        else:
            with pytest.raises(CameraError, match="attempts exhausted"):
                source.grab(0.7)
            assert source.state == CameraState.ERROR
            assert final_open.reads == 2 and final_open.released.is_set()
        assert failed_open.released.is_set()


def test_simulated_product_order_metadata_and_faults(tmp_path: Path) -> None:
    for number in range(4):
        _image(tmp_path / f"{number}.png")
    paths = items_from_folder(tmp_path)
    items = [
        SimItem(item.image_path, item.fov_id, "golden.png", "PCB", f"sn-{item.fov_id}", {"boxes": []})
        for item in paths
    ]
    order = []
    with DatasetConveyorSource(items, seed=42, loop=True) as source:
        for _ in range(8):
            frame = source.grab()
            fov = frame.metadata["fov_id"]
            order.append(fov)
            assert frame.metadata == {
                "fov_id": fov,
                "golden_path": "golden.png",
                "product_code": "PCB",
                "serial_number": f"sn-{fov}",
                "ground_truth": {"boxes": []},
                "simulated": True,
            }
            frame.metadata["ground_truth"]["boxes"].append("unshared")
    assert order == ["2", "1", "3", "0"] * 2

    def sample() -> list[str]:
        results = []
        with DatasetConveyorSource(
            items, seed=42, loop=True, p_timeout=0.25, p_corrupt=0.25, p_disconnect=0.25
        ) as source:
            for _ in range(12):
                try:
                    assert source.grab() is not None
                    results.append("frame")
                except (CameraError, ImageInvalidError) as exc:
                    results.append(type(exc).__name__)
        return results

    assert (
        sample()
        == sample()
        == [
            "CameraError",
            "CameraTimeout",
            "ImageInvalidError",
            "CameraTimeout",
            "CameraError",
            "CameraError",
            "frame",
            "CameraTimeout",
            "ImageInvalidError",
            "CameraTimeout",
            "CameraTimeout",
            "CameraError",
        ]
    )


def test_deeppcb_parses_commas_and_whitespace(tmp_path: Path) -> None:
    group = tmp_path / "group123"
    _image(group / "123/123001_test.jpg")
    _image(group / "123/123001_temp.jpg")
    label = group / "123_not/123001.txt"
    label.parent.mkdir()
    label.write_text("1 2 3 4 2\n5, 6, 7,8,6\n", encoding="utf-8")
    (tmp_path / "test.txt").write_text(
        "group123/123/123001.jpg group123/123_not/123001.txt\n", encoding="utf-8"
    )
    (item,) = items_from_deeppcb(tmp_path)
    assert item.fov_id == "123001"
    assert item.serial_number == "DPCB-123-123001"
    assert item.ground_truth["boxes"] == [
        {"x1": 1, "y1": 2, "x2": 3, "y2": 4, "type": 2},
        {"x1": 5, "y1": 6, "x2": 7, "y2": 8, "type": 6},
    ]


@pytest.mark.data
def test_deeppcb_official_manifest_and_image() -> None:
    if not deeppcb_available():
        pytest.skip("DeepPCB is not available")
    items = items_from_deeppcb(DEEPPCB_DIR)
    assert items and items[0].ground_truth["boxes"]
    with DatasetConveyorSource(items[:1]) as source:
        frame = source.grab()
        assert frame.image.size
        assert frame.metadata["fov_id"] == items[0].fov_id
        assert source.grab() is None


def test_factory_and_optional_genicam_dependency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert create_source("file", path=tmp_path).info.simulated
    assert create_source("folder", dir=tmp_path).info.simulated
    assert create_source("video", uri=tmp_path / "video.avi").info.simulated
    assert not create_source("webcam", uri=0).info.simulated
    assert not create_source("rtsp", uri="rtsp://camera/stream").info.simulated
    assert create_source("sim", items=[]).info.simulated
    monkeypatch.setitem(sys.modules, "harvesters", None)
    genicam = create_source("genicam")
    assert not genicam.info.simulated
    with pytest.raises(CameraError, match="harvesters"):
        genicam.open()
    with pytest.raises(ValueError, match="Unknown camera"):
        create_source("unknown")
