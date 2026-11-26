"""Synthetic tests for label identification and pipeline traceability."""

from collections.abc import Iterator
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from core.decision_engine import DecisionEngine
from core.errors import ErrorCode, RecipeError
from core.inspection_pipeline import InspectionPipeline
from core.models import BBox, Frame, InspectionContext, Verdict
from core.recipe import ROI, DecisionRules, InspectorConfig, Recipe
from scripts.make_label_samples import make_label, paste_label, render_ean13
from vision.ocr import codes, inspector, text_ocr
from vision.ocr.codes import CodeResult, read_codes
from vision.ocr.inspector import OcrInspector
from vision.ocr.serial import SerialPolicy, extract_serial
from vision.ocr.text_ocr import TextLine, read_text

_CONTEXT = InspectionContext("SYNTHETIC")
_POLYGON = ((1.0, 2.0), (3.0, 2.0), (3.0, 4.0), (1.0, 4.0))


@pytest.fixture(scope="module", autouse=True)
def single_opencv_thread() -> Iterator[None]:
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_qr_roundtrip(turns: int) -> None:
    serial = "PCB-012345"
    image = np.ascontiguousarray(np.rot90(make_label(serial), turns))
    result = next(code for code in read_codes(image) if code.kind == "qr")
    assert (result.symbology, result.text, result.confidence) == ("QR", serial, None)
    height, width = image.shape[:2]
    assert all(0 <= x < width and 0 <= y < height for x, y in result.polygon)


def test_qr_reads_multiple_regions() -> None:
    left = make_label("PCB-012345")[:, :145]
    right = make_label("PCB-654321")[:, :145]
    combined = np.hstack((left, right))
    assert {code.text for code in read_codes(combined) if code.kind == "qr"} == {"PCB-012345", "PCB-654321"}


def test_ean13_roundtrip_with_qr() -> None:
    serial = "5901234123457"
    image = make_label(serial, include_ean13=True)
    found = {(code.kind, code.symbology, code.text) for code in read_codes(image, budget_ms=200)}
    assert ("barcode", "EAN_13", serial) in found
    assert ("qr", "QR", serial) in found


@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        ("1010001011010111101111010110111010101001110111001010001001011100101", ("EAN_8", "96385074")),
        ("101001110100100110111001001101101011110011001010101", None),  # UPC-E 04252614
    ],
)
def test_opencv_ean8_and_upce_support(bits: str, expected: tuple[str, str] | None) -> None:
    width = 4 * len(bits)
    image = np.full((120, width + 68), 255, dtype=np.uint8)
    image[20:100, 34 : 34 + width] = np.repeat([0 if bit == "1" else 255 for bit in bits], 4)
    points = np.array([[[33, 99], [33, 20], [34 + width, 20], [34 + width, 99]]], np.float32)
    ok, decoded, types = cv2.barcode.BarcodeDetector().decodeWithType(image, points)
    assert ((types[0], decoded[0]) if ok else None) == expected


def test_opencv_reports_upca_without_ean13_prefix() -> None:
    image = render_ean13("0036000291452")
    points = np.array([[[86, 163], [86, 20], [277, 20], [277, 163]]], np.float32)
    ok, decoded, types = cv2.barcode.BarcodeDetector().decodeWithType(image, points)
    assert ok and (types[0], decoded[0]) == ("UPC_A", "036000291452")


def test_decoder_timeout_returns_while_native_work_is_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    started = Event()
    release = Event()

    def stall(*_args: object) -> None:
        started.set()
        assert release.wait(2)

    monkeypatch.setattr(codes, "_scan", stall)
    try:
        assert read_codes(np.zeros((64, 64), dtype=np.uint8), budget_ms=30) == []
        assert started.is_set()
        assert codes._slot.locked()
    finally:
        release.set()


@pytest.mark.parametrize(
    ("pattern", "observed", "serial"),
    [
        (r"[A-Z]{3}-[0-9]{5}", "  pcb - oI sB8 ", "PCB-01588"),
        (r"[A-Z]{4}-[0-9]{4}", " 8015-1234", "BOIS-1234"),
        (r"[A-Z0-9]{2}[0-9]{4}", "B8SOI8", "B85018"),
        (r"[A-Z]{2}[A-Z0-9][0-9]", "b0sS", "BOS5"),
        (r"[A-Z0-9]{4}", "sB01", "SB01"),
        (r"[0-9-][0-9]", "O1", None),
        (r"(?:[A-Z]{2}|[0-9]{2})-[0-9]{4}", "O1-2345", None),
        (r"[BO][A-Z]-[12][0-9]", "8I-2O", "BI-20"),
        (r"[A-Z]{2}-[0-9]{4}", "A?-1234", None),
    ],
)
def test_serial_normalizes_only_constrained_positions(
    pattern: str, observed: str, serial: str | None
) -> None:
    result = extract_serial([], [TextLine(observed, 0.9, _POLYGON)], SerialPolicy([pattern]))
    assert result.serial == serial


def test_serial_code_beats_conflicting_text() -> None:
    code = CodeResult("qr", "QR", " PCB-012345 ", _POLYGON)
    line = TextLine("PCB-654321", 0.99, _POLYGON)
    assert extract_serial([code], [line], SerialPolicy()).source == "qr"
    assert extract_serial([code], [line], SerialPolicy(prefer="text")).serial == "PCB-012345"
    matching = TextLine("PCB-012345", 0.91, _POLYGON)
    assert extract_serial([code], [matching], SerialPolicy(prefer="text")).source == "text"
    invalid_code = CodeResult("qr", "QR", "PCB-O12345", _POLYGON)
    assert extract_serial([invalid_code], [], SerialPolicy()).serial is None


def test_serial_rejects_ambiguity_in_codes_and_text() -> None:
    qr = CodeResult("qr", "QR", "PCB-012345", _POLYGON)
    barcode = CodeResult("barcode", "EAN_13", "5901234123457", _POLYGON)
    lines = [TextLine("PCB-012345", 0.95, _POLYGON), TextLine("PCB-123456", 0.55, _POLYGON)]
    assert extract_serial([qr, barcode], lines, SerialPolicy()).reason == "ambiguous_codes"
    assert extract_serial([], lines, SerialPolicy()).reason == "ambiguous_text"
    assert extract_serial([qr, qr], lines, SerialPolicy()).serial == "PCB-012345"


def test_inspector_on_blank_image() -> None:
    blank = np.full((100, 200, 3), 255, dtype=np.uint8)
    output = OcrInspector().inspect(blank, _CONTEXT)
    assert output.ok and output.defects == []
    assert output.extra == {
        "serial": None,
        "serial_source": None,
        "codes": [],
        "text": [],
        "reason": "serial_not_found",
    }


def test_inspector_handles_engine_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_image: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
        raise RuntimeError("model error")

    monkeypatch.setattr(text_ocr, "_recognize", fail)
    output = OcrInspector().inspect(np.zeros((80, 80, 3), dtype=np.uint8), _CONTEXT)
    assert not output.ok
    assert output.error_code == ErrorCode.MODEL_INFERENCE_FAILED
    assert output.error == "model error"


def test_inspector_uses_recipe_roi_and_offsets_polygons(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    image[10:80, 30:130] = 90
    recipe = Recipe(
        name="SYNTHETIC",
        rois=[ROI(name="label", x=30, y=10, w=100, h=70)],
        inspectors=InspectorConfig(ocr=True, ocr_roi="label"),
    )

    def fake_codes(crop: np.ndarray) -> list[CodeResult]:
        assert crop.shape == (70, 100, 3) and np.all(crop == 90)
        return [CodeResult("qr", "QR", "PCB-012345", _POLYGON)]

    def fake_text(crop: np.ndarray) -> list[tuple[np.ndarray, str, float]]:
        assert crop.shape == (70, 100, 3) and np.all(crop == 90)
        return [(np.array(_POLYGON), "PCB-012345", 0.9)]

    monkeypatch.setattr(inspector, "read_codes", fake_codes)
    monkeypatch.setattr(text_ocr, "_recognize", fake_text)
    adapter = OcrInspector.from_recipe(recipe, Path("."))
    result = adapter.inspect(image, _CONTEXT)
    assert result.ok
    assert result.extra["serial"] == "PCB-012345"
    assert result.extra["serial_source"] == "qr"
    for key in ("codes", "text"):
        assert result.extra[key][0]["polygon"][0] == (31, 12)
    out_of_bounds = adapter.inspect(image[:60], _CONTEXT)
    assert not out_of_bounds.ok and out_of_bounds.error_code == ErrorCode.IMAGE_INVALID

    recipe.inspectors.ocr_roi = "missing"
    with pytest.raises(RecipeError, match="missing"):
        OcrInspector.from_recipe(recipe, Path("."))


def test_text_reader_recognizes_printed_serial() -> None:
    label = make_label("PCB-012345")
    lines = read_text(label, BBox(140, 36, 270, 60))
    assert extract_serial([], lines, SerialPolicy()).serial == "PCB-012345"
    assert all(140 <= x < 410 and 36 <= y < 96 for line in lines for x, y in line.polygon)


def test_pipeline_gets_serial_and_reviews_missing_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(text_ocr, "read_text", lambda *_: [])
    recipe = Recipe(
        name="SYNTHETIC",
        inspectors=InspectorConfig(golden=False, ocr=True),
        rules=DecisionRules(require_serial=True),
    )
    adapter = OcrInspector.from_recipe(recipe, Path("."))
    pipeline = InspectionPipeline(recipe, [adapter], DecisionEngine())
    present = pipeline.run(Frame(make_label("PCB-012345"), 1, "synthetic"), InspectionContext(recipe.name))
    missing = pipeline.run(
        Frame(np.zeros((80, 80, 3), dtype=np.uint8), 2, "synthetic"), InspectionContext(recipe.name)
    )
    assert (present.context.serial_number, present.verdict) == ("PCB-012345", Verdict.PASS)
    assert (missing.context.serial_number, missing.verdict) == (None, Verdict.REVIEW)


def test_paste_synthetic_label_preserves_source() -> None:
    board = np.zeros((500, 640, 3), dtype=np.uint8)
    label = make_label("PCB-012345")
    composite = paste_label(board, label, margin=10)
    assert np.array_equal(composite[10:166, 150:630], label)
    assert not board.any()
