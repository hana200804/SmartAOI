"""Pipeline + threaded service tests with fake inspectors / engine (no worker modules needed)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from app.services.inspection_service import InspectionService, QueueFullError
from core.errors import CameraTimeout, DatabaseError, ErrorCode, InferenceError
from core.inspection_pipeline import InspectionPipeline, required_inspectors
from core.interfaces import Inspector
from core.models import (
    BBox,
    Decision,
    Defect,
    DefectSource,
    Frame,
    InspectionContext,
    InspectorOutput,
    Verdict,
)
from core.recipe import InspectorConfig, Recipe


class FakeEngine:
    """Minimal stand-in: error -> REVIEW, any defect -> FAIL, else PASS."""

    def decide(self, outputs, rules, *, required=frozenset(), critical_rois=frozenset(), serial_number=None):
        if any(not o.ok for o in outputs):
            return Decision(
                Verdict(rules.on_system_error),
                ["SYSTEM_ERROR"],
                next(o.error_code for o in outputs if not o.ok),
            )
        missing = required - {o.inspector for o in outputs}
        if missing:
            return Decision(Verdict.REVIEW, [f"MISSING: {sorted(missing)}"])
        if any(o.defects for o in outputs):
            return Decision(Verdict.FAIL, ["DEFECT"])
        return Decision(Verdict.PASS, [])


class StubInspector(Inspector):
    def __init__(self, name="golden", defects=0, raise_exc=None, delay=0.0):
        self.name, self._n, self._exc, self._delay = name, defects, raise_exc, delay

    def inspect(self, image, context):
        if self._delay:
            time.sleep(self._delay)
        if self._exc:
            raise self._exc
        d = [Defect("short", 0.9, BBox(1, 2, 3, 4), DefectSource.GOLDEN) for _ in range(self._n)]
        return InspectorOutput(self.name, ok=True, defects=d)


class MemRepo:
    def __init__(self, fail=False):
        self.saved, self.fail = [], fail

    def save_result(self, result):
        if self.fail:
            raise DatabaseError("disk full")
        self.saved.append(result)
        return len(self.saved)


def make(inspectors, repo=None, **recipe_kw):
    recipe = Recipe(name="T", inspectors=InspectorConfig(golden=True), **recipe_kw)
    return InspectionPipeline(recipe, inspectors, FakeEngine(), repository=repo)


@pytest.fixture
def frame(synthetic_board):
    return Frame(image=synthetic_board, frame_id=1, source_id="test")


@pytest.fixture
def ctx():
    return InspectionContext(product_code="T", serial_number="SN1")


def test_pass_and_fail(frame, ctx):
    assert make([StubInspector()]).run(frame, ctx).verdict is Verdict.PASS
    r = make([StubInspector(defects=2)]).run(frame, ctx)
    assert r.verdict is Verdict.FAIL and len(r.defects) == 2
    assert r.total_ms > 0 and r.outputs[0].elapsed_ms > 0


@pytest.mark.parametrize("exc", [InferenceError("boom"), ValueError("bug")])
def test_inspector_exception_never_pass(frame, ctx, exc):
    r = make([StubInspector(raise_exc=exc)]).run(frame, ctx)
    assert r.verdict is not Verdict.PASS
    assert r.error_code in (ErrorCode.MODEL_INFERENCE_FAILED, ErrorCode.INTERNAL)


@pytest.mark.parametrize(
    "image",
    [None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.float32)],
    ids=["none", "empty", "float"],
)
def test_invalid_image_is_system_error(ctx, image):
    r = make([StubInspector()]).run(Frame(image=image, frame_id=1, source_id="t"), ctx)
    assert r.verdict is not Verdict.PASS and r.error_code == ErrorCode.IMAGE_INVALID


def test_size_mismatch(frame, ctx):
    r = make([StubInspector()], image_width=100, image_height=100).run(frame, ctx)
    assert r.error_code == ErrorCode.IMAGE_SIZE_MISMATCH and r.verdict is not Verdict.PASS


def test_missing_required_inspector(frame, ctx):
    r = make([]).run(frame, ctx)  # recipe enables golden but no inspector given
    assert r.verdict is Verdict.REVIEW


def test_acquisition_error(ctx):
    r = make([StubInspector()]).run_acquisition_error(ctx, CameraTimeout("no frame"))
    assert r.verdict is not Verdict.PASS and r.error_code == ErrorCode.CAMERA_TIMEOUT


def test_db_failure_downgrades_pass(frame, ctx):
    r = make([StubInspector()], repo=MemRepo(fail=True)).run(frame, ctx)
    assert r.verdict is Verdict.REVIEW and any("DB_WRITE_FAILED" in x for x in r.reasons)
    r = make([StubInspector(defects=1)], repo=MemRepo(fail=True)).run(frame, ctx)
    assert r.verdict is Verdict.FAIL  # a FAIL stays FAIL


def test_required_inspectors():
    rec = Recipe(name="x", inspectors=InspectorConfig(golden=True, anomaly=True))
    assert required_inspectors(rec) == {"golden", "anomaly"}


# ---------------------------------------------------------------- threaded service
def test_service_many_units_in_order(frame, ctx):
    repo = MemRepo()
    svc = InspectionService(make([StubInspector()], repo=repo), max_queue=64)
    seen = []
    svc.add_listener(lambda r, f: seen.append(r.inspection_id))
    svc.start()
    try:
        futs = [svc.submit(frame, InspectionContext(product_code="T", part_id=i)) for i in range(50)]
        results = [f.result(timeout=5) for f in futs]
    finally:
        svc.stop()
    assert [r.context.part_id for r in results] == list(range(50))
    assert len(repo.saved) == 50 and len(seen) == 50
    st = svc.stats()
    assert st["processed"] == 50 and st["latency_ms_p95"] is not None


def test_service_queue_full_and_sync_timeout(frame, ctx):
    svc = InspectionService(make([StubInspector(delay=0.3)]), max_queue=1)
    svc.start(warmup=False)
    try:
        svc.submit(frame, ctx)  # taken by worker
        time.sleep(0.05)
        svc.submit(frame, ctx)  # fills queue
        with pytest.raises(QueueFullError):
            svc.submit(frame, ctx)
        with pytest.raises((TimeoutError, QueueFullError)):
            svc.inspect_sync(frame, ctx, timeout_s=0.01)
    finally:
        svc.stop()
    assert svc.rejected >= 1


def test_service_listener_error_does_not_kill_worker(frame, ctx):
    svc = InspectionService(make([StubInspector()]))
    svc.add_listener(lambda r, f: (_ for _ in ()).throw(RuntimeError("bad listener")))
    svc.start()
    try:
        assert svc.inspect_sync(frame, ctx).verdict is Verdict.PASS
        assert svc.inspect_sync(frame, ctx).verdict is Verdict.PASS
    finally:
        svc.stop()


def test_service_does_not_block_caller(frame, ctx):
    svc = InspectionService(make([StubInspector(delay=0.2)]))
    svc.start()
    try:
        t = time.perf_counter()
        fut = svc.submit(frame, ctx)
        assert (time.perf_counter() - t) < 0.05  # GUI thread returns immediately
        assert fut.result(timeout=3).verdict is Verdict.PASS
        assert threading.current_thread() is threading.main_thread()
    finally:
        svc.stop()
