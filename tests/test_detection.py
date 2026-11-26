from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.errors import ErrorCode, ModelNotFoundError
from core.models import BBox, DefectSource, InspectionContext
from core.recipe import Recipe
from evaluation.detection_eval import (
    ImageResult,
    average_precision,
    data_paths,
    image_files,
    operating_metrics,
)
from vision.detection import inspector as detection_inspector
from vision.detection.inspector import DetectorInspector, load_detector
from vision.detection.tiling import predict_tiled
from vision.detection.yolo_onnx import Detection, YoloOnnxDetector, class_nms, decode_yolo, letterbox
from vision.golden.library import GoldenLibrary
from vision.preprocessing.image_io import load_image, save_image


def test_letterbox_inverse_mapping() -> None:
    image = np.zeros((31, 97, 3), np.uint8)
    tensor, transform = letterbox(image, 64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    original = np.array([[3.0, 5.0, 71.0, 28.0]])
    boxed = original.copy()
    boxed[:, 0::2] = boxed[:, 0::2] * (transform.resized_width / transform.width) + transform.left
    boxed[:, 1::2] = boxed[:, 1::2] * (transform.resized_height / transform.height) + transform.top
    np.testing.assert_array_equal(transform.restore(boxed), original)


def test_nms_and_decode_are_classwise() -> None:
    _, transform = letterbox(np.zeros((64, 64, 3), np.uint8), 64)
    box = BBox(12, 13, 16, 14)
    first = Detection(0, "open", 0.9, box)
    duplicate = Detection(0, "open", 0.5, box)
    second = Detection(1, "short", 0.7, box)
    assert class_nms([duplicate, second, first], 0.5) == [first, second]
    raw = np.array(
        [[[20, 20, 20], [20, 20, 20], [16, 16, 16], [14, 14, 14], [0.9, 0.5, 0.1], [0.1, 0.2, 0.7]]],
        dtype=np.float32,
    )
    detections = decode_yolo(raw, transform, ("open", "short"), 0.25, 0.5)
    assert [(d.class_id, d.bbox) for d in detections] == [(0, box), (1, box)]


def test_tiles_merge_global_boxes() -> None:
    image = np.zeros((10, 18, 3), np.uint8)
    image[3:5, 8:10] = 255

    class FakeDetector:
        iou = 0.5

        def predict(self, tile: np.ndarray) -> list[Detection]:
            y, x = np.where(tile[..., 0] == 255)
            return [Detection(0, "open", 0.9, BBox(int(x.min()), int(y.min()), 2, 2))]

    detections = predict_tiled(FakeDetector(), image, tile=10, overlap=0.25)
    assert len(detections) == 1
    assert detections[0].bbox == BBox(8, 3, 2, 2)


def test_invalid_image_is_fail_safe(tmp_path: Path) -> None:
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"fake checkpoint")
    detector = SimpleNamespace(model_path=model, input_mode="test", backend="onnxruntime", device="cpu")
    inspector = DetectorInspector(detector)
    output = inspector.inspect(np.empty((0, 30, 3), np.uint8), InspectionContext("demo"))
    assert not output.ok
    assert output.error_code == ErrorCode.IMAGE_INVALID
    assert not output.defects
    assert output.extra == {"backend": "onnxruntime", "device": "cpu"}


def test_missing_model_from_recipe(tmp_path: Path) -> None:
    recipe = Recipe(name="demo", inspectors={"detector": True, "detector_model": "missing.onnx"})
    with pytest.raises(ModelNotFoundError, match="missing.onnx"):
        DetectorInspector.from_recipe(recipe, tmp_path)


def test_composite_uses_fov_and_fails_if_missing(tmp_path: Path) -> None:
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"fake checkpoint")
    test = np.full((8, 8, 3), 100, np.uint8)
    save_image(tmp_path / "one.png", np.full_like(test, 60))

    def predict(image: np.ndarray) -> list[Detection]:
        np.testing.assert_array_equal(image[0, 0], [100, 60, 40])
        return [Detection(0, "open", 0.9, BBox(0, 0, 2, 2))]

    detector = SimpleNamespace(
        model_path=model, input_mode="composite", predict=predict, backend="onnxruntime", device="cpu"
    )
    inspector = DetectorInspector(detector, golden=GoldenLibrary(library_dir=tmp_path))
    output = inspector.inspect(test, InspectionContext("demo", fov_id="one"))
    assert output.ok and output.defects[0].source is DefectSource.DETECTOR
    failed = inspector.inspect(test, InspectionContext("demo", fov_id="unknown"))
    assert not failed.ok and failed.error_code == ErrorCode.IMAGE_INVALID


def test_cuda_unavailable_falls_back_to_onnx_with_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    model = tmp_path / "detector.onnx"
    model.write_bytes(b"fake ONNX model")
    onnx = SimpleNamespace(
        model_path=model, backend="onnxruntime", device="cpu", input_mode="test", predict=lambda image: []
    )
    monkeypatch.setattr(detection_inspector, "YoloOnnxDetector", lambda *args, **kwargs: onnx)
    monkeypatch.setattr(detection_inspector, "cuda_available", lambda: False)

    recipe = Recipe(name="demo", inspectors={"detector_model": model.name, "detector_backend": "cuda"})
    inspector = DetectorInspector.from_recipe(recipe, tmp_path)
    result = inspector.inspect(np.zeros((8, 8, 3), np.uint8), InspectionContext("demo"))
    assert result.ok
    assert result.extra == {"backend": "onnxruntime", "device": "cpu"}
    assert inspector.version.endswith("(onnxruntime/cpu)")
    assert "falling back to ONNX CPU" in caplog.text


def test_missing_cuda_checkpoint_does_not_fall_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model = tmp_path / "detector.onnx"
    onnx = SimpleNamespace(model_path=model, imgsz=640, input_mode="test")
    monkeypatch.setattr(detection_inspector, "YoloOnnxDetector", lambda *args, **kwargs: onnx)
    monkeypatch.setattr(detection_inspector, "cuda_available", lambda: True)

    with pytest.raises(ModelNotFoundError, match="detector.pt"):
        load_detector(model, backend="cuda")


def test_cuda_inference_error_returns_failed_inspector_output(tmp_path: Path) -> None:
    model = tmp_path / "detector.pt"
    model.write_bytes(b"fake checkpoint")

    def fail(image: np.ndarray) -> list[Detection]:
        raise RuntimeError("CUDA inference failed")

    detector = SimpleNamespace(
        model_path=model, input_mode="test", predict=fail, backend="pytorch", device="cuda:0"
    )
    output = DetectorInspector(detector).inspect(np.zeros((8, 8, 3), np.uint8), InspectionContext("demo"))
    assert not output.ok and output.error_code == ErrorCode.MODEL_INFERENCE_FAILED
    assert not output.defects
    assert output.extra == {"backend": "pytorch", "device": "cuda:0"}


@pytest.mark.data
def test_cuda_and_onnx_parity_on_official_deeppcb() -> None:
    data = Path("datasets/processed/deeppcb_yolo/official/data.yaml")
    checkpoint = Path("models/deeppcb_yolo11n_official.pt")
    onnx_path = checkpoint.with_suffix(".onnx")
    if not all(path.is_file() for path in (data, checkpoint, onnx_path)):
        pytest.skip("Local official DeepPCB data or matching YOLO11n artifacts are absent")
    _, directory, names = data_paths(data)
    paths = image_files(directory) if directory.is_dir() else []
    if len(paths) < 5:
        pytest.skip("The official DeepPCB test images are absent or incomplete")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA is unavailable")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("ultralytics")
    onnx_recipe = Recipe(name="deeppcb", inspectors={"detector_model": str(onnx_path)})
    cuda_recipe = Recipe(
        name="deeppcb", inspectors={"detector_model": str(onnx_path), "detector_backend": "cuda"}
    )
    onnx = DetectorInspector.from_recipe(onnx_recipe, Path.cwd()).detector
    cuda = DetectorInspector.from_recipe(cuda_recipe, Path.cwd()).detector
    assert onnx.device == "cpu"
    assert cuda.device == "cuda:0"
    assert cuda.names == onnx.names == names

    for index in range(5):
        path = paths[index * (len(paths) - 1) // 4]
        image = load_image(path)
        expected, actual = onnx.predict(image), cuda.predict(image)
        assert actual and len(actual) == len(expected), path.name
        for found, baseline in zip(actual, expected, strict=True):
            assert (found.class_id, found.class_name) == (baseline.class_id, baseline.class_name), path.name
            assert found.confidence == pytest.approx(baseline.confidence, abs=1e-3), path.name
            np.testing.assert_allclose(found.bbox.xyxy, baseline.bbox.xyxy, rtol=0, atol=1, err_msg=path.name)


def test_operating_metrics_and_confusion_include_misses() -> None:
    box, missed = BBox(0, 0, 10, 10), BBox(30, 0, 8, 8)
    rows = [
        ImageResult("hit", [(0, box)], [Detection(0, "open", 0.9, box), Detection(0, "open", 0.6, box)]),
        ImageResult("miss", [(0, missed)], [Detection(1, "short", 0.8, missed)]),
    ]
    names = ("open", "short")
    result = operating_metrics(rows, names, 0.25)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 1)
    assert result["image_level"]["missed_defect_rate"] == 0.5
    assert result["confusion_matrix"]["values"] == [[1, 1, 0], [0, 0, 0], [1, 0, 0]]
    ap = average_precision(rows, names)
    assert ap["map50"] == pytest.approx(51 / 101)
    assert ap["per_class"]["short"]["ap50"] is None


@pytest.mark.slow
def test_smoke_onnx_boxes_stay_inside_image() -> None:
    pytest.importorskip("onnxruntime")
    model = Path("models/deeppcb_yolo11n_smoke.onnx")
    images = Path("datasets/processed/deeppcb_yolo/official/images/test")
    if not (model.is_file() and images.is_dir()):
        pytest.skip("The local smoke ONNX or prepared DeepPCB data is absent")
    image = load_image(next(images.glob("*.jpg")))[20:530, 0:600]
    detector = YoloOnnxDetector(model, conf=0.01, providers=["CPUExecutionProvider"])
    output = DetectorInspector(detector).inspect(image, InspectionContext("smoke"))
    assert output.ok and output.defects
    h, w = image.shape[:2]
    for defect in output.defects:
        x1, y1, x2, y2 = defect.bbox.xyxy
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
