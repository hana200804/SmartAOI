"""Keep native video diagnostics for authenticated URLs out of application logs."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class PrivateVideoCapture:
    """Proxy a credentialed FFmpeg capture over pipes to a trusted child."""

    def __init__(self, uri: str, timeout_ms: int) -> None:
        # Send credentials over stdin so they also stay out of the process command line.
        self._process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._output = self._process.stdout
        input_pipe = self._process.stdin
        assert input_pipe is not None and self._output is not None
        try:
            with input_pipe:
                pickle.dump((uri, timeout_ms), input_pipe)
        except OSError:
            self.release()
            raise

    def isOpened(self) -> bool:
        try:
            self._properties: dict[int, float] | None = pickle.load(self._output)
        except (EOFError, OSError, pickle.UnpicklingError):
            self._properties = None
        return self._properties is not None

    def get(self, property_id: int) -> float:
        return self._properties.get(property_id, 0.0) if self._properties else 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            return pickle.load(self._output)
        except (EOFError, OSError, pickle.UnpicklingError):
            return False, None

    def interrupt(self) -> None:
        self._process.kill()

    def release(self) -> None:
        self.interrupt()
        self._process.wait()
        self._output.close()


def _main() -> None:
    # The duplicated stream is reserved for frames, even with OpenCV debug logging enabled.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output, open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())

        import cv2

        uri, timeout_ms = pickle.load(sys.stdin.buffer)
        capture = cv2.VideoCapture(
            uri,
            cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms],
        )
        try:
            if not capture.isOpened():
                pickle.dump(None, output)
                return
            properties = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)
            pickle.dump({key: capture.get(key) for key in properties}, output)
            output.flush()
            while True:
                pickle.dump(capture.read(), output, protocol=pickle.HIGHEST_PROTOCOL)
                output.flush()
        finally:
            capture.release()


if __name__ == "__main__":
    _main()
