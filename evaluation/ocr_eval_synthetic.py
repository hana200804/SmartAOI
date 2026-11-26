"""Measure QR, EAN-13, and OCR on seeded synthetic labels."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from scripts.make_label_samples import ean13_check_digit, make_label, render_ean13
from vision.ocr.codes import read_codes
from vision.ocr.serial import SerialPolicy, extract_serial
from vision.ocr.text_ocr import read_text, warmup

_SCENARIOS = ("clean", "blur", "noise", "rotation", "scale", "low_contrast", "jpeg", "combined")
_PATHS = ("qr", "barcode", "ocr")


def _perturb(image: np.ndarray, scenario: str, rng: np.random.Generator) -> np.ndarray:
    if scenario in ("rotation", "combined"):
        height, width = image.shape[:2]
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-10, 10), 1.0)
        image = cv2.warpAffine(image, transform, (width, height), borderValue=(255, 255, 255))
    if scenario in ("scale", "combined"):
        scale = rng.uniform(0.5, 1.0)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if scenario in ("blur", "combined"):
        sigma = rng.uniform(0.0, 2.0)
        if sigma > 0:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
    if scenario in ("low_contrast", "combined"):
        image = np.rint(image * rng.uniform(0.16, 0.45) + 110).astype(np.uint8)
    if scenario in ("noise", "combined"):
        noise = rng.normal(0, rng.uniform(3, 18), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if scenario in ("jpeg", "combined"):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 30])
        if not ok:
            raise OSError("JPEG perturbation could not encode the label")
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise OSError("JPEG perturbation could not decode the label")
    return image


def _summary(samples: list[tuple[bool, float]]) -> dict[str, int | float]:
    matches, times = zip(*samples, strict=True)
    return {
        "samples": len(samples),
        "exact_matches": sum(matches),
        "exact_match_rate": sum(matches) / len(samples),
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def evaluate(labels: int, seed: int) -> dict[str, Any]:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    policy = SerialPolicy()
    warmup()
    read_codes(make_label("PCB-000001"), budget_ms=200)
    results: dict[str, dict[str, list[tuple[bool, float]]]] = {
        scenario: {path: [] for path in _PATHS} for scenario in _SCENARIOS
    }
    for index, number in enumerate(rng.choice(1_000_000, size=labels, replace=False)):
        prefix = ("PCB", "BIS", "AOI", "SN")[index % 4]
        serial = f"{prefix}-{number:06d}"
        barcode_payload = f"590123{number:06d}"
        barcode_serial = barcode_payload + ean13_check_digit(barcode_payload)
        label = make_label(serial)
        barcode_label = render_ean13(barcode_serial)
        for scenario, samples in results.items():
            qr_image = _perturb(label, scenario, rng)
            text_image = _perturb(label[:, 140:], scenario, rng)
            barcode_image = _perturb(barcode_label, scenario, rng)

            started = perf_counter()
            qr_codes = read_codes(qr_image)
            qr_ms = (perf_counter() - started) * 1000
            samples["qr"].append((any(c.kind == "qr" and c.text == serial for c in qr_codes), qr_ms))

            started = perf_counter()
            text = extract_serial([], read_text(text_image), policy)
            ocr_ms = (perf_counter() - started) * 1000
            samples["ocr"].append((text.serial == serial, ocr_ms))

            started = perf_counter()
            barcodes = read_codes(barcode_image)
            barcode_ms = (perf_counter() - started) * 1000
            samples["barcode"].append(
                (any(c.kind == "barcode" and c.text == barcode_serial for c in barcodes), barcode_ms)
            )

    return {
        "simulated": True,
        "label_sets": labels,
        "seed": seed,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "rapidocr_onnxruntime": version("rapidocr-onnxruntime"),
        "onnxruntime": version("onnxruntime"),
        "platform": platform.platform(),
        "code_budget_ms": 60,
        "perturbations": {
            "blur_sigma_px": [0, 2],
            "noise_sigma_levels": [3, 18],
            "rotation_degrees": [-10, 10],
            "scale": [0.5, 1.0],
            "contrast_multiplier": [0.16, 0.45],
            "contrast_offset_levels": 110,
            "jpeg_quality": 30,
            "combined": "rotation, scale, blur, low contrast, noise, JPEG in that order",
        },
        "overall": {
            path: _summary([sample for r in results.values() for sample in r[path]]) for path in _PATHS
        },
        "by_scenario": {
            scenario: {path: _summary(samples) for path, samples in paths.items()}
            for scenario, paths in results.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("evaluation/reports/ocr_synthetic.json"))
    args = parser.parse_args()
    if not 1 <= args.labels <= 1_000_000:
        parser.error("--labels must be between 1 and 1000000")
    report = evaluate(args.labels, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
