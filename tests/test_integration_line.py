"""End-to-end: PLC simulator -> station -> camera sim -> pipeline -> SQLite -> PLC result.

Uses a throw-away project root (tmp_path) with its own recipe and synthetic images,
so it does not depend on downloaded datasets or trained models.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from app.services.app_context import AppContext
from app.services.line_runner import LineRunner
from core.config import AppConfig
from core.models import Verdict
from database.repository import HistoryFilter
from industrial.camera.sim_source import DatasetConveyorSource, SimItem


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def project(tmp_path: Path, synthetic_board: np.ndarray) -> tuple[Path, list[SimItem]]:
    (tmp_path / "configs" / "recipes").mkdir(parents=True)
    recipe = {
        "name": "itest",
        "version": "1.0.0",
        "board_type": "bare_pcb",
        "alignment": "none",
        "inspectors": {"golden": False},
        "rules": {"on_system_error": "REVIEW"},
    }
    (tmp_path / "configs" / "recipes" / "itest.yaml").write_text(yaml.safe_dump(recipe))
    items = []
    for i in range(6):
        p = tmp_path / "imgs" / f"u{i}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imencode(".png", synthetic_board)[1].tofile(str(p))
        items.append(SimItem(image_path=p, fov_id=f"u{i}", product_code="itest", serial_number=f"SN{i:03d}"))
    return tmp_path, items


def _ctx(root: Path) -> AppContext:
    cfg = AppConfig(
        db_url=f"sqlite:///{root / 'data' / 'line.db'}",
        data_dir=root / "data",
        active_recipe="itest",
        plc={
            "mode": "sim",
            "host": "127.0.0.1",
            "port": _free_port(),
            "poll_ms": 20,
            "heartbeat_timeout_ms": 2000,
            "inspection_timeout_ms": 5000,
        },
    )
    return AppContext(root=root, config=cfg)


def _run(ctx: AppContext, source, units: int, timeout: float = 30.0) -> LineRunner:
    ctx.load_recipe("itest")
    runner = LineRunner(ctx, source, cycle_time_s=0.15)
    runner.start()
    t0 = time.time()
    try:
        while runner.units < units and time.time() - t0 < timeout:
            time.sleep(0.05)
        time.sleep(0.3)  # let the PLC consume the last result
        runner.stats_snapshot = runner.stats()
    finally:
        runner.stop()
    return runner


@pytest.mark.timeout(60)
def test_line_end_to_end_every_unit_persisted_once(project):
    root, items = project
    ctx = _ctx(root)
    try:
        runner = _run(ctx, DatasetConveyorSource(items, loop=True, seed=1), units=12)
        rows = ctx.repository.query(HistoryFilter(), limit=1000, offset=0)
        plc = runner.stats_snapshot["plc"]
    finally:
        ctx.close()
    assert runner.units >= 12
    assert len(rows) == runner.units  # no lost / duplicated history rows
    assert all(r.simulated for r in rows)
    part_ids = [r.part_id for r in rows]
    assert len(part_ids) == len(set(part_ids))  # each PLC part inspected exactly once
    assert plc["pass"] + plc["fail"] + plc["review"] >= 12 and plc["timeouts"] == 0
    assert all(r.verdict == Verdict.PASS.value or r.verdict == Verdict.PASS for r in rows)
    assert {r.serial_number for r in rows} <= {f"SN{i:03d}" for i in range(6)}


@pytest.mark.timeout(60)
def test_line_camera_faults_never_pass(project):
    root, items = project
    ctx = _ctx(root)
    try:
        src = DatasetConveyorSource(items, loop=True, seed=3, p_timeout=0.3, p_corrupt=0.3)
        runner = _run(ctx, src, units=15, timeout=40)
        rows = ctx.repository.query(HistoryFilter(), limit=1000, offset=0)
    finally:
        ctx.close()
    faulty = [r for r in rows if r.error_code]
    assert faulty, "fault injection should have produced camera errors"
    for r in faulty:
        assert str(getattr(r.verdict, "value", r.verdict)) != "PASS"
    assert len(rows) == runner.units


@pytest.mark.timeout(60)
def test_stop_waits_for_in_flight_unit(project):
    """Stopping the line mid-inspection must not record units after stop() returns."""
    from core.inspection_pipeline import InspectionPipeline
    from core.interfaces import Inspector
    from core.models import InspectorOutput

    class Slow(Inspector):
        name = "golden"

        def inspect(self, image, context):
            time.sleep(0.4)
            return InspectorOutput("golden", ok=True)

    root, items = project
    ctx = _ctx(root)
    try:
        ctx.load_recipe("itest")
        ctx.service.set_pipeline(
            InspectionPipeline(ctx.recipe, [Slow()], ctx.engine, repository=ctx.repository)
        )
        runner = LineRunner(ctx, DatasetConveyorSource(items, loop=True, seed=2), cycle_time_s=0.05)
        runner.start()
        t0 = time.time()
        while runner.units < 2 and time.time() - t0 < 20:
            time.sleep(0.02)
        time.sleep(0.15)  # stop while the next unit is mid-inspection
        runner.stop()
        units_at_stop = runner.units
        rows_at_stop = ctx.repository.count(HistoryFilter())
        time.sleep(1.0)
        assert runner.units == units_at_stop, "a unit finished after stop() returned"
        assert ctx.repository.count(HistoryFilter()) == rows_at_stop == units_at_stop
    finally:
        ctx.close()


def test_missing_model_degrades_to_review(project):
    root, _ = project
    rec = root / "configs" / "recipes" / "itest.yaml"
    data = yaml.safe_load(rec.read_text())
    data["inspectors"] = {"golden": False, "anomaly": True, "anomaly_model": "models/does_not_exist.pt"}
    rec.write_text(yaml.safe_dump(data))
    ctx = _ctx(root)
    try:
        ctx.load_recipe("itest")
        assert [s.available for s in ctx.inspector_status] == [False]
        from core.models import Frame

        img = np.zeros((64, 64, 3), np.uint8)
        res = ctx.service.inspect_sync(Frame(img, 1, "t"), ctx.make_context(), 10)
        assert res.verdict is Verdict.REVIEW
        events = ctx.repository.events(limit=20)
        assert any("MODEL_UNAVAILABLE" in str(e.code) for e in events)
    finally:
        ctx.close()
