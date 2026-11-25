"""Read QR codes and linear barcodes with OpenCV."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from vision.ocr._image import Polygon, crop_image, polygon

CodeKind = Literal["qr", "barcode"]


@dataclass(frozen=True)
class CodeResult:
    kind: CodeKind
    symbology: str
    text: str
    polygon: Polygon
    confidence: float | None = None


_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartaoi-code")
_slot = Lock()


def read_codes(image: np.ndarray, budget_ms: float = 60.0) -> list[CodeResult]:
    """Return codes found within a wall-clock budget, in input pixel coordinates.

    A native OpenCV call can outlive the deadline. One worker and no pending
    queue bound the amount of background work after a deadline.
    """
    image = crop_image(image, None)
    if not isfinite(budget_ms) or budget_ms < 0:
        raise ValueError("The code reader budget must be finite and nonnegative")
    deadline = perf_counter() + budget_ms / 1000
    if not budget_ms or not _slot.acquire(timeout=max(0.0, deadline - perf_counter())):
        return []
    results: list[CodeResult] = []
    try:
        future = _worker.submit(_run_scan, image, deadline, results)
    except BaseException:
        _slot.release()
        raise
    try:
        future.result(timeout=max(0.0, deadline - perf_counter()))
    except TimeoutError:
        if future.done():
            future.result()
    return results.copy()


def _run_scan(image: np.ndarray, deadline: float, results: list[CodeResult]) -> None:
    try:
        _scan(image, deadline, results)
    finally:
        _slot.release()


def _variants(gray: np.ndarray) -> Iterator[tuple[np.ndarray, int, float]]:
    yield gray, 0, 1.0
    if max(gray.shape) <= 800:
        yield cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0, 2.0
    yield cv2.createCLAHE(clipLimit=2.0).apply(gray), 0, 1.0
    yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1], 0, 1.0
    for turns, rotation in enumerate(
        (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE), start=1
    ):
        yield cv2.rotate(gray, rotation), turns, 1.0


def _original_points(points: np.ndarray, shape: tuple[int, int], turns: int, scale: float) -> np.ndarray:
    height, width = shape
    x, y = points.T
    if turns == 1:
        x, y = width - 1 - y, x
    elif turns == 2:
        x, y = width - 1 - x, height - 1 - y
    elif turns == 3:
        x, y = y, height - 1 - x
    return (np.column_stack((x, y)) + 0.5) / scale - 0.5


def _qr_scan(
    detector: cv2.GraphicalCodeDetector, image: np.ndarray, deadline: float
) -> tuple[tuple[str, ...], np.ndarray | None]:
    _, texts, points, _ = detector.detectAndDecodeMulti(image)
    if not any(texts) and perf_counter() < deadline:
        text, single_points, _ = detector.detectAndDecode(image)
        if text:
            return (text,), single_points
    return texts, points


def _append(
    results: list[CodeResult],
    kind: CodeKind,
    texts: tuple[str, ...],
    symbologies: tuple[str, ...],
    points: np.ndarray | None,
    shape: tuple[int, int],
    turns: int,
    scale: float,
) -> bool:
    """Record new regions and report whether any detected region remains unread."""
    if points is None:
        return True
    boxes = points.reshape(-1, 4, 2)
    decoded = 0
    for text, symbology, box in zip(texts, symbologies, boxes, strict=False):
        if not text or not symbology or symbology == "NONE":
            continue
        decoded += 1
        coords = _original_points(box, shape, turns, scale)
        center = tuple(coords.mean(axis=0).tolist())
        if any(
            found.kind == kind
            and cv2.pointPolygonTest(np.asarray(found.polygon, np.float32), center, False) >= 0
            for found in results
        ):
            continue
        results.append(CodeResult(kind, symbology, text, polygon(coords)))
    return decoded < len(boxes) or not decoded


def _scan(image: np.ndarray, deadline: float, results: list[CodeResult]) -> None:
    if perf_counter() >= deadline:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    low, high, _, _ = cv2.minMaxLoc(gray)
    if low == high or min(gray.shape) <= 10:
        return
    qr = cv2.QRCodeDetector()
    aruco = cv2.QRCodeDetectorAruco()
    barcode = cv2.barcode.BarcodeDetector()
    for variant, turns, scale in _variants(gray):
        if perf_counter() >= deadline:
            return
        if min(variant.shape) <= 20:
            continue
        start = len(results)
        texts, points = _qr_scan(qr, variant, deadline)
        need_qr = True
        if perf_counter() < deadline:
            need_qr = _append(results, "qr", texts, ("QR",) * len(texts), points, gray.shape, turns, scale)
        if perf_counter() < deadline:
            _, texts, types, points = barcode.detectAndDecodeWithType(variant)
            if perf_counter() < deadline:
                _append(results, "barcode", texts, types, points, gray.shape, turns, scale)
        if need_qr and perf_counter() < deadline:
            texts, points = _qr_scan(aruco, variant, deadline)
            if perf_counter() < deadline:
                _append(results, "qr", texts, ("QR",) * len(texts), points, gray.shape, turns, scale)
        if perf_counter() >= deadline:
            return
        for result in results[start:]:
            # Leave other code regions available to later preprocessing passes.
            cv2.fillConvexPoly(gray, np.rint(result.polygon).astype(np.int32), 255)
