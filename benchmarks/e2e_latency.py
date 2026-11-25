"""Measure batch-one application and Modbus latency on the simulated demo line."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import psutil

from app.cli import make_line_source
from app.services.app_context import AppContext
from app.services.line_runner import LineRunner
from benchmarks.bench_detector import hardware
from benchmarks.line_common import cuda_memory, drained, isolated_config
from core.config import AppConfig
from core.inspection_pipeline import InspectionPipeline
from core.models import Frame, InspectionContext, InspectionResult
from core.recipe import Recipe
from evaluation.common_metrics import distribution
from industrial.camera.base import CameraSource
from industrial.plc.register_map import Reg
from industrial.plc.station import StationEvent

LOG = logging.getLogger(__name__)
CASES = {
    "deeppcb": ("deeppcb", False),
    "visa": ("visa", False),
    "deeppcb_extended": ("deeppcb", True),
}
TARGET_MS = 100.0


def ms(start: float, end: float | None = None) -> float:
    return ((perf_counter() if end is None else end) - start) * 1000


def start_context(config: AppConfig, recipe_name: str, extended: bool) -> tuple[AppContext, dict[str, float]]:
    started = perf_counter()
    ctx = AppContext(config=config, operator="e2e-benchmark")
    timings = {"app_context": ms(started)}
    load = ctx.recipes.load
    warmup = InspectionPipeline.warmup

    def load_recipe(name: str) -> Recipe:
        start = perf_counter()
        recipe = load(name)
        timings["recipe_load"] = ms(start)
        if extended:
            settings = recipe.inspectors.model_copy(
                update={"ocr": True, "detector": True, "detector_model": "models/deeppcb_yolo11n_smoke.onnx"}
            )
            recipe = recipe.model_copy(update={"inspectors": settings})
        return recipe

    def warm_pipeline(pipeline: InspectionPipeline) -> None:
        start = perf_counter()
        warmup(pipeline)
        timings["warmup"] = ms(start)

    try:
        start = perf_counter()
        with (
            patch.object(ctx.recipes, "load", load_recipe),
            patch.object(InspectionPipeline, "warmup", warm_pipeline),
        ):
            ctx.load_recipe(recipe_name)
        timings["load_recipe_with_build_and_warmup"] = ms(start)
        timings["total"] = ms(started)
        unavailable = [item.name for item in ctx.inspector_status if not item.available]
        if unavailable:
            raise RuntimeError(f"Demo inspectors unavailable: {unavailable}")
    except BaseException:
        ctx.close()
        raise
    return ctx, timings


@dataclass(frozen=True)
class Case:
    name: str
    samples: int
    warmup_units: int
    cycle: float
    seed: int


@dataclass
class UnitTrace:
    grab_started: float
    grab_finished: float
    submitted: float
    image_shape: tuple[int, ...]
    pipeline_started: float | None = None
    pipeline_finished: float | None = None
    image_store_ms: float | None = None
    db_ms: float | None = None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    timing_keys = rows[0]["ms"].keys()
    summary = {
        key: {
            "samples": len(values),
            **distribution(values),
        }
        for key in timing_keys
        if (values := [row["ms"][key] for row in rows if row["ms"][key] is not None])
    }
    inspectors = sorted({name for row in rows for name in row["inspector_ms"]})
    return {
        "ms": summary,
        "inspector_ms": {
            name: {"samples": len(values), **distribution(values)}
            for name in inspectors
            if (values := [row["inspector_ms"][name] for row in rows if name in row["inspector_ms"]])
        },
        "strictly_under_target": {
            stage: sum(row["ms"][stage] is not None and row["ms"][stage] < TARGET_MS for row in rows)
            for stage in ("acquisition_to_result", "plc_trigger_to_accept")
        },
        "verdicts": dict(Counter(row["verdict"] for row in rows)),
        "inspector_errors": dict(Counter(name for row in rows for name in row["inspector_errors"])),
    }


def measure_line(
    ctx: AppContext, source: CameraSource, case: Case
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Time calls on the instances used by LineRunner and correlate by part id."""
    service = ctx.service
    assert service is not None
    pipeline = service.pipeline
    grab, submit, inspect = source.grab, service.submit, pipeline.run
    store, persist = ctx.image_store.save, ctx.repository.save_result
    latest_capture: tuple[float, float] | None = None
    traces: dict[int, UnitTrace] = {}
    plc_timing: dict[int, float] = {}
    rows: list[dict[str, Any]] = []
    completed = Event()
    failures: list[Exception] = []
    total_units = case.samples + case.warmup_units
    active_trace: UnitTrace | None = None

    def timed_grab(timeout_s: float = 2.0) -> Frame | None:
        nonlocal latest_capture
        start = perf_counter()
        frame = grab(timeout_s)
        latest_capture = (start, perf_counter())
        return frame

    def timed_submit(frame: Frame, context: InspectionContext) -> Future:
        submitted = perf_counter()
        assert latest_capture is not None and context.part_id is not None
        traces[context.part_id] = UnitTrace(*latest_capture, submitted, frame.image.shape)
        return submit(frame, context)

    def timed_pipeline(frame: Frame, context: InspectionContext) -> InspectionResult:
        nonlocal active_trace
        assert context.part_id is not None
        trace = traces[context.part_id]
        active_trace = trace
        trace.pipeline_started = perf_counter()
        try:
            return inspect(frame, context)
        finally:
            trace.pipeline_finished = perf_counter()
            active_trace = None

    def timed_image_store(
        inspection_id: str, raw: np.ndarray | None, annotated: np.ndarray | None, when: datetime
    ) -> tuple[str | None, str | None]:
        start = perf_counter()
        try:
            return store(inspection_id, raw, annotated, when)
        finally:
            assert active_trace is not None
            active_trace.image_store_ms = ms(start)

    def timed_db(result: InspectionResult, *, recipe: Recipe | None = None) -> int:
        start = perf_counter()
        try:
            return persist(result, recipe=recipe)
        finally:
            assert active_trace is not None
            active_trace.db_ms = ms(start)

    def on_unit(result: InspectionResult) -> None:
        returned = perf_counter()
        try:
            part_id = result.context.part_id
            assert part_id is not None
            trace = traces.pop(part_id)
            assert trace.pipeline_started is not None and trace.pipeline_finished is not None
            rows.append(
                {
                    "part_id": part_id,
                    "simulated": result.context.simulated,
                    "image_shape": trace.image_shape,
                    "verdict": result.verdict.value,
                    "error_code": result.error_code,
                    "ms": {
                        "acquisition": ms(trace.grab_started, trace.grab_finished),
                        "acquisition_handoff": ms(trace.grab_finished, trace.submitted),
                        "submit_to_pipeline": ms(trace.submitted, trace.pipeline_started),
                        "inspect_and_decide": result.total_ms,
                        "pipeline_including_persistence": ms(trace.pipeline_started, trace.pipeline_finished),
                        "image_store": trace.image_store_ms,
                        "db_write": trace.db_ms,
                        "submit_to_result": ms(trace.submitted, returned),
                        "acquisition_to_result": ms(trace.grab_started, returned),
                    },
                    "inspector_ms": {output.inspector: output.elapsed_ms for output in result.outputs},
                    "inspector_errors": {
                        output.inspector: output.error_code for output in result.outputs if not output.ok
                    },
                }
            )
            if len(rows) == total_units:
                assert runner.client is not None
                runner.client.write(Reg.PLC_MODE, 1)
                completed.set()
        except Exception as error:
            failures.append(error)
            completed.set()
            raise

    def on_station_event(event: StationEvent) -> None:
        part_id = event["part_id"]
        if part_id is not None and event.get("kind") == "result_acknowledged":
            assert runner.simulator is not None
            plc_timing[part_id] = float(runner.simulator.stats()["cycle_ms"])

    runner = LineRunner(ctx, source, cycle_time_s=case.cycle, on_unit=on_unit)
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(source, "grab", timed_grab))
        hooks.enter_context(patch.object(service, "submit", timed_submit))
        hooks.enter_context(patch.object(pipeline, "run", timed_pipeline))
        hooks.enter_context(patch.object(ctx.image_store, "save", timed_image_store))
        hooks.enter_context(patch.object(ctx.repository, "save_result", timed_db))
        try:
            runner.start()
            assert runner.station is not None
            runner.station.on_event(on_station_event)
            deadline = (case.cycle + runner.cfg.inspection_timeout_ms / 1000) * total_units + 5
            if not completed.wait(deadline):
                raise TimeoutError(f"SIMULATED {case.name}: collected {len(rows)} of {total_units} units")
            if failures:
                raise RuntimeError("Could not record unit timings") from failures[0]
            if not drained(runner, timeout_s=runner.cfg.inspection_timeout_ms / 1000 + 1):
                raise TimeoutError(f"SIMULATED {case.name}: last PLC handshake did not drain")
            stats = runner.stats()
        finally:
            runner.stop()
    for row in rows:
        row["ms"]["plc_trigger_to_accept"] = plc_timing.get(row["part_id"])
    if any(row["ms"]["db_write"] is None for row in rows):
        raise RuntimeError(f"SIMULATED {case.name}: missing SQLite write timings")
    return rows, {
        "db_rows": ctx.repository.count(),
        "plc_timings_observed": len(plc_timing),
        "plc_timing_missing_part_ids": [
            row["part_id"] for row in rows if row["ms"]["plc_trigger_to_accept"] is None
        ],
        **stats,
    }


def run_case(case: Case) -> dict[str, Any]:
    line, extended = CASES[case.name]
    recipe_name, source = make_line_source(line, seed=case.seed)
    with TemporaryDirectory(prefix="smartaoi-e2e-") as temp:
        cfg = isolated_config(Path(temp))
        cold_ctx, cold = start_context(cfg, recipe_name, extended)
        cold_ctx.close()
        ctx, warm = start_context(cfg, recipe_name, extended)
        try:
            cuda = cuda_memory()
            service = ctx.service
            assert service is not None
            inspector_info = [
                {
                    "name": item.name,
                    "version": item.version,
                    "providers": inspector.detector.session.get_providers()
                    if item.name == "detector"
                    else None,
                }
                for item, inspector in zip(ctx.inspector_status, service.pipeline.inspectors, strict=True)
            ]
            rows, counts = measure_line(ctx, source, case)
        finally:
            ctx.close()

    measured = rows[case.warmup_units :]
    return {
        "case": case.name,
        "line": line,
        "recipe": recipe_name,
        "recipe_extended_in_memory": extended,
        "simulated": True,
        "inspectors": inspector_info,
        "cuda": cuda,
        "settings": {
            "warmup_units": case.warmup_units,
            "samples": case.samples,
            "seed": case.seed,
            "cycle_s": case.cycle,
            "plc_poll_ms": cfg.plc.poll_ms,
            "images": cfg.images.model_dump(),
        },
        "startup_ms": {"cold": cold, "warm": warm},
        "counters": counts,
        "warmup_rows": rows[: case.warmup_units],
        "summary": summarize(measured),
        "rows": measured,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--samples", default=30, type=int)
    parser.add_argument("--warmup-units", default=5, type=int)
    parser.add_argument("--cycle", default=0.8, type=float)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--output", default=Path("benchmarks/reports/e2e_latency.json"), type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup_units < 0 or not (isfinite(args.cycle) and args.cycle > 0):
        parser.error("Samples and cycle must be positive; warmup units must be nonnegative")
    selected = args.case or list(CASES)
    if len(set(selected)) != len(selected):
        parser.error("Do not repeat a case")
    report = {
        "simulated": True,
        "command": [sys.executable, "-m", "benchmarks.e2e_latency", *sys.argv[1:]],
        "batch": 1,
        "target_ms_strict": TARGET_MS,
        "environment": {
            **hardware(),
            "physical_ram_bytes": psutil.virtual_memory().total,
            "opencv_threads": cv2.getNumThreads(),
        },
        "cases": {},
    }
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
        for name in selected:
            results = pool.submit(
                run_case, Case(name, args.samples, args.warmup_units, args.cycle, args.seed)
            ).result()
            report["cases"][name] = results
            LOG.info("SIMULATED %s %s", name, results["summary"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    LOG.info("Report written to %s", args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
