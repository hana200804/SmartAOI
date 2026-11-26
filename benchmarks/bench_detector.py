"""Benchmark YOLO with identical input geometry and postprocessing across backends."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import random
import resource
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import cv2
import psutil

from core.models import InspectionContext
from evaluation.common_metrics import distribution
from evaluation.detection_eval import (
    ImageResult,
    average_precision,
    data_paths,
    image_files,
    load_ground_truth,
)
from training.torch_comparison import TorchComparisonDetector
from training.train_yolo import data_info
from vision.detection.inspector import DetectorInspector, load_detector
from vision.detection.yolo_onnx import YoloOnnxDetector, decode_yolo, letterbox
from vision.preprocessing.image_io import load_image


@dataclass(frozen=True)
class Case:
    backend: str
    size: int
    model: Path
    images: list[Path]
    warmup: int
    runs: int
    threads: int
    conf: float
    iou: float
    inspector_checkpoint: Path | None = None


def measure(case: Case) -> dict[str, Any]:
    """Measure each variant in a fresh process, after dependency imports."""
    cv2.setNumThreads(1)
    if case.backend.startswith("inspector_"):
        return measure_inspector(case)
    is_torch = case.backend.startswith("torch")
    cuda = is_torch and "cuda" in case.backend
    if is_torch:
        import torch

        import_module("ultralytics")
        if cuda and not torch.cuda.is_available():
            return {"backend": case.backend, "imgsz": case.size, "skipped": "PyTorch CUDA unavailable"}
    else:
        from onnxruntime import get_available_providers

        get_available_providers()

    rss = psutil.Process().memory_info
    baseline_rss = rss().rss
    start = perf_counter()
    if is_torch:
        detector = TorchComparisonDetector(
            case.model,
            case.size,
            case.conf,
            case.iou,
            "cuda:0" if cuda else "cpu",
            case.threads,
            half=case.backend.endswith("fp16"),
        )
    else:
        detector = YoloOnnxDetector(
            case.model, case.size, case.conf, case.iou, ["CPUExecutionProvider"], threads=case.threads
        )
    names, infer = detector.names, detector.infer
    startup_ms = (perf_counter() - start) * 1000
    images = [load_image(path) for path in case.images]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    measurements = []
    for index in range(case.warmup + case.runs):
        image = images[index % len(images)]
        start = perf_counter()
        tensor, transform = letterbox(image, case.size)
        pre = perf_counter()
        raw = infer(tensor)
        inf = perf_counter()
        decode_yolo(raw, transform, names, case.conf, case.iou)
        post = perf_counter()
        if index >= case.warmup:
            measurements.append(
                tuple((b - a) * 1000 for a, b in ((start, post), (start, pre), (pre, inf), (inf, post)))
            )
    latency = {
        name: distribution(values)
        for name, values in zip(
            ("total", "preprocessing", "inference", "postprocessing"),
            zip(*measurements, strict=True),
            strict=True,
        )
    }
    return {
        "backend": case.backend,
        "imgsz": case.size,
        "model": case.model.name,
        "model_size_bytes": case.model.stat().st_size,
        "startup_ms": startup_ms,
        "latency_ms": latency,
        "fps": 1000 / latency["total"]["mean"],
        "rss_baseline_bytes": baseline_rss,
        "rss_final_bytes": rss().rss,
        "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
        "gpu": torch.cuda.get_device_name() if cuda else None,
    }


def measure_inspector(case: Case) -> dict[str, Any]:
    cuda = case.backend == "inspector_cuda"
    if cuda:
        import torch

        torch.set_num_threads(case.threads)
    detector = load_detector(
        case.model,
        backend="cuda" if cuda else "onnx",
        checkpoint=case.inspector_checkpoint,
        imgsz=case.size,
        conf=case.conf,
        iou=case.iou,
        threads=case.threads,
    )
    if cuda and (detector.backend != "pytorch" or not detector.device.startswith("cuda:")):
        raise RuntimeError("CUDA benchmark requires an active CUDA inspector")
    inspector = DetectorInspector(detector)
    context = InspectionContext("detector-benchmark")
    images = [load_image(path) for path in case.images]
    if cuda:
        torch.cuda.reset_peak_memory_stats(detector.device)
    measurements = []
    for index in range(case.warmup + case.runs):
        image = images[index % len(images)]
        start = perf_counter()
        output = inspector.inspect(image, context)
        elapsed_ms = (perf_counter() - start) * 1000
        if not output.ok:
            raise RuntimeError(f"Inspector error {output.error_code}: {output.error}")
        if index >= case.warmup:
            measurements.append(elapsed_ms)
    latency = distribution(measurements)
    return {
        "backend": detector.backend,
        "device": detector.device,
        "imgsz": detector.imgsz,
        "model": inspector.version,
        "entry_point": "DetectorInspector.inspect",
        "latency_ms": {"total": latency},
        "fps": 1000 / latency["mean"],
        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(detector.device) if cuda else None,
        "gpu": torch.cuda.get_device_name(detector.device) if cuda else None,
    }


def compare_int8(
    fp32_model: Path,
    int8_model: Path,
    size: int,
    args: argparse.Namespace,
    paths: list[Path],
    root: Path,
    names: tuple[str, ...],
) -> dict[str, Any]:
    from onnxruntime.capi.onnxruntime_pybind11_state import NotImplemented as UnsupportedOperator
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(fp32_model, int8_model, weight_type=QuantType.QUInt8)
    report = {"imgsz": size, "sample_images": [path.stem for path in paths], "weight_type": "QUInt8"}
    try:
        runtime = [
            YoloOnnxDetector(
                model, size, args.ap_conf, args.iou, ["CPUExecutionProvider"], threads=args.threads
            )
            for model in (fp32_model, int8_model)
        ]
    except UnsupportedOperator as exc:
        return {**report, "skipped": str(exc)}
    results: list[list[ImageResult]] = [[], []]
    for image_path in paths:
        image = load_image(image_path)
        label_path = root / "labels" / "test" / f"{image_path.stem}.txt"
        expected = load_ground_truth(label_path, image.shape[1], image.shape[0], len(names))
        for detector, rows in zip(runtime, results, strict=True):
            rows.append(ImageResult(image_path.stem, expected, detector.predict(image)))
    fp32, int8 = (average_precision(rows, names) for rows in results)
    return {
        **report,
        "fp32": fp32,
        "int8": int8,
        "int8_minus_fp32": {metric: int8[metric] - fp32[metric] for metric in ("map50", "map50_95")},
    }


def hardware() -> dict[str, Any]:
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": psutil.cpu_count(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        **{key: version(key) for key in ("numpy", "torch", "ultralytics", "onnxruntime")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pt", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path, help="Static 640-pixel model")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/reports/detector_benchmark.json"))
    parser.add_argument("--sizes", type=int, nargs="+", choices=(640, 512, 416), default=(640, 512, 416))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--inspector", action="store_true", help="Measure DetectorInspector.inspect at 640 pixels"
    )
    parser.add_argument(
        "--int8", action="store_true", help="Benchmark dynamic INT8 only after matched 100-image AP"
    )
    args = parser.parse_args()
    if args.runs < 200 or args.warmup < 1 or args.threads < 1:
        parser.error("Use at least 200 runs, one warmup and one CPU thread")
    if args.inspector and (args.sizes != [640] or args.int8):
        parser.error("Use --sizes 640 and omit --int8 with --inspector")
    cv2.setNumThreads(1)
    root, directory, names = data_paths(args.data)
    info = data_info(args.data)
    if args.inspector and info["input_mode"] != "test":
        parser.error("--inspector requires a dataset with test-image input mode")
    paths = image_files(directory)
    if not paths or (args.int8 and len(paths) < 100):
        parser.error("Need test images, with at least 100 for --int8")
    random.Random(args.seed).shuffle(paths)
    selected = paths[:16]
    runs, accuracy = [], []
    with TemporaryDirectory(dir=args.pt.resolve().parent) as temporary:
        work = Path(temporary)
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
            for size in args.sizes:
                fp32_model = args.onnx
                if size != 640:
                    staged = work / f"{args.pt.stem}_{size}.pt"
                    shutil.copy2(args.pt, staged)
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "training.train_yolo",
                            "--weights",
                            str(staged),
                            "--imgsz",
                            str(size),
                            "--input-mode",
                            info["input_mode"],
                        ],
                        check=True,
                    )
                    fp32_model = staged.with_suffix(".onnx")
                if args.inspector:
                    cases = {"inspector_onnx": fp32_model}
                    if not args.cpu_only:
                        cases["inspector_cuda"] = fp32_model
                else:
                    cases = {"torch_cpu_fp32": args.pt, "ort_cpu_fp32": fp32_model}
                    if not args.cpu_only:
                        cases.update(torch_cuda_fp32=args.pt, torch_cuda_fp16=args.pt)
                if args.int8:
                    quantized = work / f"{args.pt.stem}_{size}_dynamic_int8.onnx"
                    result = compare_int8(fp32_model, quantized, size, args, paths[:100], root, names)
                    accuracy.append(result)
                    if "int8" in result:
                        cases["ort_cpu_dynamic_int8"] = quantized
                for backend, model in cases.items():
                    case = Case(
                        backend,
                        size,
                        model,
                        selected,
                        args.warmup,
                        args.runs,
                        args.threads,
                        args.conf,
                        args.iou,
                        inspector_checkpoint=args.pt if backend == "inspector_cuda" else None,
                    )
                    result = pool.submit(measure, case).result()
                    logging.info("%s %d %s", backend, size, result.get("latency_ms", result.get("skipped")))
                    runs.append(result)
    run_path = Path("runs/detect") / args.pt.stem / "smartaoi_config.json"
    training = json.loads(run_path.read_text()) if run_path.is_file() else None
    report = {
        "command": [sys.executable, "-m", "benchmarks.bench_detector", *sys.argv[1:]],
        "data": str(args.data),
        "dataset": info,
        "local_short_run_epochs": training["training"]["epochs"]
        if training and training["local_short_run"]
        else None,
        "environment": hardware(),
        "images": [path.stem for path in selected],
        "settings": {
            key: getattr(args, key)
            for key in (
                "runs",
                "warmup",
                "conf",
                "ap_conf",
                "iou",
                "threads",
                "seed",
            )
        },
        "quantized_accuracy": accuracy,
        "results": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    logging.info("Report written to %s", args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
