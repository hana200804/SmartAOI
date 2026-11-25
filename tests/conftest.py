"""Shared pytest setup: make the repo root importable and provide small synthetic images."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEEPPCB_DIR = ROOT / "datasets" / "raw" / "deeppcb" / "PCBData"
VISA_DIR = ROOT / "datasets" / "raw" / "visa"


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def synthetic_board(rng: np.random.Generator) -> np.ndarray:
    """A 480x640 BGR 'PCB-like' image: dark substrate with bright traces and pads."""
    img = np.full((480, 640, 3), (40, 70, 30), np.uint8)
    for y in range(40, 460, 40):
        img[y : y + 6, 30:610] = (60, 180, 200)
    for x in range(60, 600, 90):
        img[60:420, x : x + 5] = (60, 180, 200)
    for cx, cy in [(100, 100), (300, 240), (500, 380), (520, 120)]:
        img[cy - 12 : cy + 12, cx - 18 : cx + 18] = (200, 200, 210)
    noise = rng.integers(0, 6, img.shape, dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def deeppcb_available() -> bool:
    return (DEEPPCB_DIR / "trainval.txt").exists()


def visa_available() -> bool:
    return (VISA_DIR / "pcb1").exists()
