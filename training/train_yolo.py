"""Fine-tune YOLO from a resolved config and optionally export a deployment model."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import Any

import yaml


def data_info(data: Path) -> dict[str, Any]:
    sidecar = data.parent / "dataset_info.json"
    return json.loads(sidecar.read_text()) if sidecar.is_file() else {"input_mode": "test"}


def export_onnx(weights: Path, imgsz: int | None, input_mode: str | None = None) -> Path:
    """Export a static 1x3 ONNX graph and preserve its preprocessing contract."""
    import onnx
    from ultralytics import YOLO

    mode_path = Path("runs/detect") / weights.stem / "smartaoi_config.json"
    run = json.loads(mode_path.read_text()) if mode_path.is_file() else {}
    mode = input_mode or run.get("dataset", {}).get("input_mode", "test")
    size = imgsz if imgsz is not None else run.get("training", {}).get("imgsz", 640)
    if mode not in ("test", "composite"):
        raise ValueError(f"Unknown input mode {mode!r}")
    result = Path(
        YOLO(weights).export(
            format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False, nms=False, device="cpu"
        )
    )
    graph = onnx.load(result)
    if not any(entry.domain == "" and entry.version == 17 for entry in graph.opset_import):
        raise ValueError("Export did not produce ONNX opset 17")
    prop = graph.metadata_props.add()
    prop.key, prop.value = "smartaoi_input_mode", mode
    onnx.checker.check_model(graph)
    onnx.save(graph, result)
    return result


def save_config(
    trainer: Any, *, weights: str, dataset: dict[str, Any], smoke: bool, command: list[str]
) -> None:
    import torch
    import ultralytics

    output = {
        "model": weights,
        "dataset": dataset,
        "local_short_run": smoke,
        "process_argv": command,
        "training": vars(trainer.args),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(trainer.device),
            "gpu": torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None,
        },
    }
    (trainer.save_dir / "smartaoi_config.json").write_text(json.dumps(output, indent=2, default=str) + "\n")


def train(args: argparse.Namespace) -> Path:
    from ultralytics import YOLO

    config = yaml.safe_load(args.config.read_text())
    weights = str(config.pop("model"))
    model_dir = args.models.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    initialization = Path(weights)
    if initialization.parent == Path(".") and not initialization.is_file():
        initialization = model_dir / weights
    default_data = Path(config.pop("data"))
    data = (args.data or default_data).resolve()
    info = data_info(data)
    config.update(config.pop("augmentation"))
    if args.smoke:
        config["epochs"] = args.epochs or 4
        config["close_mosaic"] = min(config["close_mosaic"], 1)
    elif args.epochs is not None:
        config["epochs"] = args.epochs
    if args.batch is not None:
        config["batch"] = args.batch
    if args.workers is not None:
        config["workers"] = args.workers
    if not 0 <= config.get("workers", 2) <= 2 or not 0 < config["batch"] <= 8:
        raise ValueError("Use workers=0..2 and batch=1..8")
    if args.smoke and not 1 <= config["epochs"] <= 10:
        raise ValueError("Local smoke is limited to 1..10 epochs")
    if args.fraction is not None:
        config["fraction"] = args.fraction
    if args.device is not None:
        config["device"] = args.device
    name = args.name or args.config.stem + ("_smoke" if args.smoke else "")
    model = YOLO(initialization)
    model.add_callback(
        "on_pretrain_routine_end",
        partial(save_config, weights=weights, dataset=info, smoke=args.smoke, command=sys.argv),
    )
    model.train(
        **config,
        data=str(data),
        deterministic=True,
        cache=False,
        project=str(Path("runs/detect").resolve()),
        name=name,
        amp=not args.no_amp,
        plots=True,
    )
    trainer = model.trainer
    target = model_dir / f"{trainer.save_dir.name}.pt"
    shutil.copy2(trainer.best, target)
    logging.info("Best weights: %s", target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--device")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--weights", type=Path, help="Export an existing checkpoint")
    parser.add_argument("--imgsz", type=int, help="Static export size, defaults to training size or 640")
    parser.add_argument("--input-mode", choices=("test", "composite"))
    args = parser.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if not args.weights and not args.config:
        parser.error("Provide a training config or --weights")
    weights = args.weights or train(args)
    if args.export or args.weights:
        logging.info("ONNX: %s", export_onnx(weights, args.imgsz, args.input_mode))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
