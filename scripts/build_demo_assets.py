"""Build the demo line assets from downloaded public datasets.

DeepPCB line (bare PCB, golden-sample recipe ``deeppcb_demo``):
* ``datasets/raw/deeppcb/golden_library/<fov>.jpg``  -> symlinks to the defect-free templates
* ``datasets/processed/demo_deeppcb/manifest.json``  -> product stream mixing
  - DEFECTIVE units: real DeepPCB test images (defects annotated by the dataset authors)
  - GOOD units: template + realistic SIMULATED perturbation (sub-pixel shift, gain, noise).
    These are synthetic and labeled ``synthetic_good`` everywhere.

VisA line (assembled PCBA, anomaly recipe ``visa_pcb1_demo``):
* manifest of the official VisA test split (real good + real anomalous boards).

Usage:  .venv/bin/python scripts/build_demo_assets.py [--good-ratio 0.6] [--units 120]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from industrial.camera.sim_source import SimItem, items_from_deeppcb  # noqa: E402

log = logging.getLogger("build_demo_assets")
DEEPPCB = ROOT / "datasets" / "raw" / "deeppcb" / "PCBData"
GOLDEN_LIB = ROOT / "datasets" / "raw" / "deeppcb" / "golden_library"
OUT = ROOT / "datasets" / "processed"


def _write(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    buf.tofile(str(path))


def perturb_good(template: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Realistic acquisition variation for a GOOD board (no defect added)."""
    h, w = template.shape[:2]
    angle = rng.uniform(-0.5, 0.5)
    tx, ty = rng.uniform(-3, 3, size=2)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += (tx, ty)
    img = cv2.warpAffine(template, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gain, bias = rng.uniform(0.92, 1.08), rng.uniform(-8, 8)
    img = img.astype(np.float32) * gain + bias + rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def build_deeppcb(units: int, good_ratio: float, seed: int) -> Path:
    items = items_from_deeppcb(DEEPPCB, split="test")
    GOLDEN_LIB.mkdir(parents=True, exist_ok=True)
    for it in items:
        link = GOLDEN_LIB / f"{it.fov_id}.jpg"
        if not link.exists():
            os.symlink(os.path.relpath(Path(it.golden_path), GOLDEN_LIB), link)
    rnd = random.Random(seed)
    rng = np.random.default_rng(seed)
    chosen = rnd.sample(items, min(units, len(items)))
    out_dir = OUT / "demo_deeppcb"
    stream = []
    for i, it in enumerate(chosen):
        serial = f"DPCB-{i + 1:05d}"
        if rnd.random() < good_ratio:
            tmpl = cv2.imdecode(np.fromfile(str(it.golden_path), np.uint8), cv2.IMREAD_COLOR)
            path = out_dir / "good" / f"{it.fov_id}_good.png"
            _write(path, perturb_good(tmpl, rng))
            gt = {"label": "good", "synthetic_good": True, "boxes": []}
        else:
            path = Path(it.image_path)
            gt = {"label": "defective", "synthetic_good": False, **it.ground_truth}
        stream.append(
            {
                "image_path": str(path.relative_to(ROOT)),
                "fov_id": it.fov_id,
                "golden_path": str(Path(it.golden_path).relative_to(ROOT)),
                "product_code": "deeppcb_demo",
                "serial_number": serial,
                "ground_truth": gt,
            }
        )
    manifest = out_dir / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps({"dataset": "DeepPCB (MIT) + simulated good units", "items": stream}, indent=1)
    )
    n_good = sum(1 for s in stream if s["ground_truth"]["label"] == "good")
    log.info(
        "DeepPCB demo: %d units (%d simulated good, %d real defective) -> %s",
        len(stream),
        n_good,
        len(stream) - n_good,
        manifest,
    )
    return manifest


def build_visa(cls: str, seed: int) -> Path | None:
    root = ROOT / "datasets" / "raw" / "visa"
    split_csv = root / "split_csv" / "1cls.csv"
    if not split_csv.exists():
        log.warning("VisA not downloaded; skipping VisA demo manifest")
        return None
    stream = []
    with split_csv.open() as f:
        for i, row in enumerate(r for r in csv.DictReader(f) if r["object"] == cls and r["split"] == "test"):
            stream.append(
                {
                    "image_path": str((root / row["image"]).relative_to(ROOT)),
                    "fov_id": cls,
                    "golden_path": None,
                    "product_code": f"visa_{cls}_demo",
                    "serial_number": f"VISA-{cls.upper()}-{i + 1:05d}",
                    "ground_truth": {
                        "label": "good" if row["label"] == "normal" else "defective",
                        "mask": row.get("mask") or None,
                    },
                }
            )
    random.Random(seed).shuffle(stream)
    out = OUT / f"demo_visa_{cls}" / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": "VisA (CC BY 4.0) official test split", "items": stream}, indent=1))
    log.info("VisA demo %s: %d real units -> %s", cls, len(stream), out)
    return out


def load_manifest(path: Path) -> list[SimItem]:
    data = json.loads(path.read_text())
    return [
        SimItem(
            image_path=ROOT / d["image_path"],
            fov_id=d["fov_id"],
            golden_path=(ROOT / d["golden_path"]) if d.get("golden_path") else None,
            product_code=d["product_code"],
            serial_number=d["serial_number"],
            ground_truth=d["ground_truth"],
        )
        for d in data["items"]
    ]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=120)
    ap.add_argument("--good-ratio", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--visa-class", default="pcb1")
    a = ap.parse_args()
    build_deeppcb(a.units, a.good_ratio, a.seed)
    build_visa(a.visa_class, a.seed)


if __name__ == "__main__":
    main()
