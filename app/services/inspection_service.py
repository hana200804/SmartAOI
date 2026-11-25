"""Threaded inspection service.

One worker thread owns the pipeline (inspectors are not re-entrant and the GPU is
shared), fed by a bounded queue. Producers:

* the PLC station thread -> ``inspect_sync`` (blocks until the result or timeout),
* the GUI / batch runner -> ``submit`` (non-blocking, returns a Future).

Consumers subscribe with ``add_listener`` (the Qt layer re-emits these as signals,
so no Qt types leak into this module).
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

import numpy as np

from core.inspection_pipeline import InspectionPipeline
from core.models import Frame, InspectionContext, InspectionResult

log = logging.getLogger(__name__)

Listener = Callable[[InspectionResult, Frame | None], None]


@dataclass
class _Job:
    frame: Frame | None
    context: InspectionContext
    future: Future
    enqueued: float
    error: BaseException | None = None  # acquisition error instead of a frame


class QueueFullError(RuntimeError):
    pass


class InspectionService:
    def __init__(self, pipeline: InspectionPipeline, *, max_queue: int = 8, latency_window: int = 500):
        self._pipeline = pipeline
        self._q: queue.Queue[_Job | None] = queue.Queue(maxsize=max_queue)
        self._listeners: list[Listener] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._latency = deque(maxlen=latency_window)  # end-to-end ms (queue wait + inspection)
        self._inspect_ms = deque(maxlen=latency_window)
        self.rejected = 0

    # ------------------------------------------------------------------ lifecycle
    @property
    def pipeline(self) -> InspectionPipeline:
        return self._pipeline

    def set_pipeline(self, pipeline: InspectionPipeline) -> None:
        """Swap recipe/pipeline (e.g. product changeover). Takes effect for the next job."""
        with self._lock:
            self._pipeline = pipeline

    def start(self, warmup: bool = True) -> None:
        if self._thread and self._thread.is_alive():
            return
        if warmup:
            self._pipeline.warmup()
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name="inspection-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if not self._thread:
            return
        self._running.clear()
        with contextlib.suppress(queue.Full):
            self._q.put_nowait(None)
        self._thread.join(timeout)
        self._thread = None
        # fail any job left behind so no caller waits forever
        while True:
            try:
                job = self._q.get_nowait()
            except queue.Empty:
                break
            if job is not None and not job.future.done():
                job.future.set_exception(RuntimeError("inspection service stopped"))

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def add_listener(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Listener) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    # ------------------------------------------------------------------ producers
    def submit(self, frame: Frame, context: InspectionContext) -> Future:
        return self._enqueue(_Job(frame, context, Future(), time.perf_counter()))

    def submit_acquisition_error(self, context: InspectionContext, error: BaseException) -> Future:
        return self._enqueue(_Job(None, context, Future(), time.perf_counter(), error=error))

    def inspect_sync(
        self, frame: Frame, context: InspectionContext, timeout_s: float = 10.0
    ) -> InspectionResult:
        """Blocking helper for the PLC station thread. Raises TimeoutError / QueueFullError."""
        fut = self.submit(frame, context)
        try:
            return fut.result(timeout=timeout_s)
        except FutureTimeout as e:
            raise TimeoutError(f"inspection did not finish within {timeout_s}s") from e

    def _enqueue(self, job: _Job) -> Future:
        if not self.running:
            raise RuntimeError("inspection service is not running")
        try:
            self._q.put_nowait(job)
        except queue.Full as e:
            self.rejected += 1
            raise QueueFullError("inspection queue full") from e
        return job.future

    # ------------------------------------------------------------------ worker
    def _loop(self) -> None:
        while self._running.is_set():
            job = self._q.get()
            if job is None:
                break
            with self._lock:
                pipeline = self._pipeline
            try:
                if job.error is not None or job.frame is None:
                    err = job.error or RuntimeError("no frame")
                    result = pipeline.run_acquisition_error(job.context, err)
                else:
                    result = pipeline.run(job.frame, job.context)
            except BaseException as e:  # pipeline itself must not kill the worker
                log.exception("pipeline crashed")
                job.future.set_exception(e)
                continue
            self._latency.append((time.perf_counter() - job.enqueued) * 1000.0)
            self._inspect_ms.append(result.total_ms)
            job.future.set_result(result)
            for fn in list(self._listeners):
                try:
                    fn(result, job.frame)
                except Exception:
                    log.exception("result listener failed")

    # ------------------------------------------------------------------ monitoring
    def stats(self) -> dict:
        def pct(values: deque, p: float) -> float | None:
            return float(np.percentile(np.fromiter(values, float), p)) if values else None

        return {
            "queue_size": self._q.qsize(),
            "rejected": self.rejected,
            "processed": self._pipeline.stats.processed,
            "by_verdict": dict(self._pipeline.stats.by_verdict),
            "system_errors": self._pipeline.stats.system_errors,
            "persist_errors": self._pipeline.stats.persist_errors,
            "latency_ms_p50": pct(self._latency, 50),
            "latency_ms_p95": pct(self._latency, 95),
            "latency_ms_p99": pct(self._latency, 99),
            "inspect_ms_mean": float(np.mean(self._inspect_ms)) if self._inspect_ms else None,
        }
