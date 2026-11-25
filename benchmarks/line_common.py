"""Isolation and shutdown helpers for simulated line benchmarks."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from app.services.app_context import ROOT
from app.services.line_runner import LineRunner
from core.config import AppConfig, load_config
from industrial.plc.register_map import Reg, StatusBits
from industrial.plc.station import StationState


def isolated_config(directory: Path, *, save_images: bool = True) -> AppConfig:
    """Use a private SQLite database, image directory and loopback port."""
    db_env = "SMARTAOI_DB_URL"
    prior = os.environ.get(db_env)
    os.environ[db_env] = f"sqlite:///{directory / 'line.db'}"
    try:
        config = load_config(ROOT / "configs" / "app.yaml")
    finally:
        if prior is None:
            os.environ.pop(db_env, None)
        else:
            os.environ[db_env] = prior
    config.data_dir = directory
    if not save_images:
        config.images.save_raw = "none"
        config.images.save_result = False
    config.plc.mode = "sim"
    config.plc.host = "127.0.0.1"
    config.plc.allow_real_device = False
    with socket.socket() as sock:
        sock.bind((config.plc.host, 0))
        config.plc.port = sock.getsockname()[1]
    return config


def cuda_memory() -> dict[str, Any] | None:
    """Read PyTorch allocation only if this process initialized CUDA."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return None
    return {
        "device": torch.cuda.get_device_name(),
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
    }


def drained(runner: LineRunner, *, timeout_s: float) -> bool:
    """Wait for the issued part and its result ACK after pausing the feed."""
    assert runner.client is not None and runner.station is not None
    deadline = monotonic() + timeout_s
    while monotonic() < deadline:
        registers = runner.client.read_block(Reg.PLC_HEARTBEAT, Reg.PLC_MODE + 1)
        if (
            not registers[Reg.PLC_TRIGGER]
            and not registers[Reg.PLC_RESULT_ACK]
            and not registers[Reg.VIS_STATUS] & (StatusBits.BUSY | StatusBits.COMPLETE)
            and runner.station.state is StationState.READY
        ):
            return True
        sleep(runner.cfg.poll_ms / 1000)
    return False
