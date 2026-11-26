"""Sample the real SmartAOI LineRunner with simulated PLC and camera."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from typing import Any

import cv2
import numpy as np
import psutil
from sqlalchemy import select

from app.cli import LINES, make_line_source
from app.services.app_context import AppContext
from app.services.line_runner import LineRunner
from benchmarks.bench_detector import hardware
from benchmarks.line_common import cuda_memory, drained, isolated_config
from core.models import InspectionResult, Verdict
from database.models import Inspection
from industrial.plc.register_map import Reg

LOG = logging.getLogger(__name__)
SAMPLE_INTERVAL_S = 5.0


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def sample(runner: LineRunner, db: Path, process: psutil.Process, started: float) -> dict[str, Any]:
    stats = runner.stats()
    service = stats["service"]
    rss = process.memory_info().rss
    return {
        "elapsed_s": monotonic() - started,
        "simulated": stats["simulated"],
        "units": stats["units"],
        "verdicts": service["by_verdict"],
        "process_rss_bytes": rss,
        "cuda": cuda_memory(),
        "service_latency_ms": {name: service[f"latency_ms_{name}"] for name in ("p50", "p95", "p99")},
        "queue_size": service["queue_size"],
        "service_rejected": service["rejected"],
        "service_processed": service["processed"],
        "system_errors": service["system_errors"],
        "persist_errors": service["persist_errors"],
        "plc_timeouts": stats["plc"]["timeouts"],
        "plc_alarms": stats["plc"]["alarms"],
        "plc_parts_sent": stats["plc"]["parts_sent"],
        "station_handled": stats["station"]["handled"],
        "station_state": stats["station_state"],
        "db_bytes": file_size(db),
        "db_wal_bytes": file_size(db.with_name(db.name + "-wal")),
        "db_shm_bytes": file_size(db.with_name(db.name + "-shm")),
        "thread_count": process.num_threads(),
    }


def reconcile(
    ctx: AppContext, stats: dict[str, Any], callback_ids: list[int], camera_errors: Counter[int]
) -> dict[str, Any]:
    with ctx.db.session() as session:
        rows = session.execute(
            select(Inspection.part_id, Inspection.verdict, Inspection.error_code, Inspection.simulated)
        ).all()
    plc = stats["plc"]
    sent = int(plc["parts_sent"])
    plc_verdicts = {verdict.value: int(plc[verdict.value.lower()]) for verdict in Verdict}
    db_verdicts = Counter(row.verdict.value for row in rows)
    row_ids = Counter(row.part_id for row in rows if row.part_id is not None)
    issued_ids = set(range(1, sent + 1))
    return {
        "plc_parts_sent": sent,
        "plc_outcomes": sum(plc_verdicts.values()),
        "station_handled": stats["station"]["handled"],
        "runner_units": stats["units"],
        "service_processed": stats["service"]["processed"],
        "db_rows": len(rows),
        "db_distinct_part_ids": len(row_ids),
        "db_missing_part_ids": sorted(issued_ids.difference(row_ids)),
        "callback_missing_part_ids": sorted(issued_ids.difference(callback_ids)),
        "db_duplicate_part_ids": sorted(part_id for part_id, count in row_ids.items() if count > 1),
        "db_unexpected_part_ids": sorted(row_ids.keys() - issued_ids),
        "db_null_part_id_rows": sum(row.part_id is None for row in rows),
        "db_non_simulated_rows": sum(not row.simulated for row in rows),
        "db_verdicts": {verdict.value: db_verdicts[verdict.value] for verdict in Verdict},
        "plc_verdicts": plc_verdicts,
        "db_error_codes": dict(Counter(row.error_code for row in rows if row.error_code)),
        "db_pass_with_error_rows": sum(row.verdict is Verdict.PASS and bool(row.error_code) for row in rows),
        "injected_camera_errors": dict(camera_errors),
    }


def analyze(samples: list[dict[str, Any]]) -> dict[str, Any]:
    def summary(
        field: str, extract: Callable[[dict[str, Any]], int | float | None], divisor: float = 1.0
    ) -> dict[str, Any]:
        pairs = [
            (row["elapsed_s"] / 60, value / divisor) for row in samples if (value := extract(row)) is not None
        ]
        if not pairs:
            return {"samples": 0}
        minutes, values = np.array(pairs).T
        steady = minutes >= 1.0
        tail_count = max(1, len(values) // 5)
        early = float(np.median(values[:tail_count]))
        late = float(np.median(values[-tail_count:]))
        return {
            "samples": len(values),
            f"first_{field}": float(values[0]),
            f"last_{field}": float(values[-1]),
            f"min_{field}": float(min(values)),
            f"max_{field}": float(max(values)),
            f"early_sample_median_{field}": early,
            f"late_sample_median_{field}": late,
            f"late_minus_early_{field}": late - early,
            f"linear_{field}_per_minute": float(np.polyfit(minutes, values, 1)[0])
            if len(values) > 1
            else None,
            f"linear_after_first_minute_{field}_per_minute": (
                float(np.polyfit(minutes[steady], values[steady], 1)[0]) if steady.sum() > 1 else None
            ),
        }

    return {
        "rss": summary("MB", lambda row: row["process_rss_bytes"], 1_000_000),
        "cuda_allocated": summary("MB", lambda row: (row["cuda"] or {}).get("allocated_bytes"), 1_000_000),
        "cuda_reserved": summary("MB", lambda row: (row["cuda"] or {}).get("reserved_bytes"), 1_000_000),
        "service_latency": {
            key: summary("ms", lambda row, key=key: row["service_latency_ms"][key])
            for key in ("p50", "p95", "p99")
        },
        "max_queue_size": max(row["queue_size"] for row in samples),
        "min_threads": min(row["thread_count"] for row in samples),
        "max_threads": max(row["thread_count"] for row in samples),
    }


def plot(samples: list[dict[str, Any]], target: Path, label: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    x = [row["elapsed_s"] / 60 for row in samples]
    fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True, layout="constrained")
    axes[0].plot(x, [row["process_rss_bytes"] / 1_000_000 for row in samples], label="RSS")
    if samples[-1]["cuda"] is not None:
        axes[0].plot(
            x, [row["cuda"]["allocated_bytes"] / 1_000_000 for row in samples], label="CUDA cấp phát"
        )
    axes[0].set_ylabel("Bộ nhớ (MB)")
    axes[0].legend(loc="best")
    for key in ("p50", "p95", "p99"):
        axes[1].plot(x, [row["service_latency_ms"][key] for row in samples], label=key.upper())
    axes[1].set_ylabel("Service (ms)")
    axes[1].legend(loc="best")
    for verdict in Verdict:
        axes[2].plot(x, [row["verdicts"].get(verdict.value, 0) for row in samples], label=verdict.value)
    axes[2].set_ylabel("Số lượt")
    axes[2].set_xlabel("Thời gian (phút)")
    axes[2].legend(loc="best")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle(f"SmartAOI mô phỏng · {label}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=115)
    plt.close(fig)


def run(args: argparse.Namespace, directory: Path) -> dict[str, Any]:
    cfg = isolated_config(directory, save_images=not args.no_images)
    recipe, source = make_line_source(args.line, seed=args.seed, faults=args.faults)
    ctx = AppContext(config=cfg, operator="soak-benchmark")
    pause, paused = Event(), Event()
    ids: list[int] = []
    camera_errors: Counter[int] = Counter()

    def on_unit(result: InspectionResult) -> None:
        if result.context.part_id is not None:
            ids.append(result.context.part_id)
        for output in result.outputs:
            if output.inspector == "camera" and not output.ok and "SIMULATED" in (output.error or ""):
                camera_errors[int(output.error_code)] += 1
        if pause.is_set():
            assert runner.client is not None
            runner.client.write(Reg.PLC_MODE, 1)
            paused.set()

    runner = LineRunner(ctx, source, cycle_time_s=args.cycle, on_unit=on_unit)
    samples: list[dict[str, Any]] = []
    process = psutil.Process()
    try:
        ctx.load_recipe(recipe)
        unavailable = [status.name for status in ctx.inspector_status if not status.available]
        if unavailable:
            raise RuntimeError(f"Demo inspectors unavailable: {unavailable}")
        gpu = cuda_memory()
        if args.require_cuda and (gpu is None or not gpu["allocated_bytes"]):
            raise RuntimeError("Requested CUDA, but the demo did not allocate model memory on CUDA")
        started_at = datetime.now(UTC).isoformat()
        runner.start()
        started = monotonic()
        duration_s = args.minutes * 60
        next_s = 0.0
        while True:
            sleep(max(0.0, started + next_s - monotonic()))
            row = sample(runner, directory / "line.db", process, started)
            samples.append(row)
            LOG.info(
                "SIMULATED %s %.1fs units=%s RSS=%.1f MB station=%s P95=%s timeouts=%s",
                args.line,
                row["elapsed_s"],
                row["units"],
                row["process_rss_bytes"] / 1_000_000,
                row["station_state"],
                row["service_latency_ms"]["p95"],
                row["plc_timeouts"],
            )
            if next_s >= duration_s:
                break
            if runner.end_of_stream or not ctx.service or not ctx.service.running:
                raise RuntimeError("Simulated input or inspection worker stopped unexpectedly")
            next_s = min(next_s + SAMPLE_INTERVAL_S, duration_s)
        pause.set()
        cutoff_paused_by_callback = paused.wait(args.cycle + cfg.plc.inspection_timeout_ms / 1000 + 1.0)
        if not cutoff_paused_by_callback:
            assert runner.client is not None
            runner.client.write(Reg.PLC_MODE, 1)
        clean_drain = drained(runner, timeout_s=cfg.plc.inspection_timeout_ms / 1000 + 1.0)
        before_stop = runner.stats()
    finally:
        try:
            runner.stop()
            if runner.simulator is not None:
                after_stop = runner.stats()
                audit = reconcile(ctx, after_stop, ids, camera_errors)
        finally:
            ctx.close()

    return {
        "simulated": True,
        "started_at_utc": started_at,
        "line": args.line,
        "recipe": recipe,
        "command": [sys.executable, "-m", "benchmarks.soak_line", *sys.argv[1:]],
        "settings": {
            "minutes": args.minutes,
            "sample_interval_s": SAMPLE_INTERVAL_S,
            "cycle_s": args.cycle,
            "seed": args.seed,
            "faults": args.faults,
            "images": cfg.images.model_dump(),
            "camera_timeout_s": cfg.camera.timeout_s,
            "plc_poll_ms": cfg.plc.poll_ms,
            "inspection_timeout_ms": cfg.plc.inspection_timeout_ms,
        },
        "environment": {
            **hardware(),
            "physical_ram_bytes": psutil.virtual_memory().total,
            "opencv_threads": cv2.getNumThreads(),
            "cuda": gpu,
        },
        "samples": samples,
        "analysis": analyze(samples),
        "shutdown": {
            "pause_from_accepted_part_callback": cutoff_paused_by_callback,
            "clean_drain": clean_drain,
            "before_stop": before_stop,
            "after_stop": after_stop,
        },
        "reconciliation": audit,
        "units_per_minute_during_samples": samples[-1]["units"] * 60 / samples[-1]["elapsed_s"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", choices=sorted(LINES), required=True)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--cycle", type=float, default=0.8)
    parser.add_argument("--faults", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument(
        "--no-images", action="store_true", help="Do not save image files; still persist SQLite"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if not (isfinite(args.minutes) and args.minutes > 0 and isfinite(args.cycle) and args.cycle > 0):
        parser.error("Minutes and cycle must be positive and finite")
    if not 0 <= args.faults <= 1:
        parser.error("Faults must be in [0, 1]")
    stem = f"soak_{args.line}_{args.minutes:g}m"
    output = args.output or Path("benchmarks/reports") / f"{stem}.json"
    figure = args.plot or Path("docs/reports/assets") / f"{stem}.png"
    with TemporaryDirectory(prefix="smartaoi-soak-") as directory:
        report = run(args, Path(directory))
    report["plot"] = str(figure)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot(report["samples"], figure, f"{args.line} · {args.minutes:g} phút · lỗi camera {args.faults:.0%}")
    LOG.info("SIMULATED reconciliation %s", report["reconciliation"])
    LOG.info("Reports: %s and %s", output, figure)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
