"""Thread-safe bridge between the backend (worker / station threads) and the Qt GUI thread.

Rule for every page: NEVER call blocking backend code on the GUI thread. Use the
bridge methods below (they run work in background threads) and react to signals.
Signals emitted from background threads are delivered to GUI-thread slots through
Qt's queued connections, so slots may touch widgets freely.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from app.services.app_context import AppContext
from core.models import Frame, InspectionContext, InspectionResult

log = logging.getLogger(__name__)


class QtBridge(QObject):
    # (InspectionResult, np.ndarray | None original image)
    result_ready = Signal(object, object)
    # periodic snapshot: {"service": {...}, "line": {...} | None, "inspectors": [...], "recipe": str | None}
    stats_updated = Signal(dict)
    # "STOPPED" | "STARTING" | "RUNNING" | "ERROR: <msg>"
    line_state_changed = Signal(str)
    recipe_changed = Signal(object)  # Recipe
    recipe_failed = Signal(str)
    busy_changed = Signal(bool)

    def __init__(self, ctx: AppContext, parent: QObject | None = None, stats_interval_ms: int = 500):
        super().__init__(parent)
        self.ctx = ctx
        self.runner = None  # app.services.line_runner.LineRunner while a line is running
        self.line_name: str | None = None
        self._listener_attached = False
        self._lock = threading.Lock()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._emit_stats)
        self._timer.start(stats_interval_ms)

    # ------------------------------------------------------------------ recipes
    def load_recipe_async(self, name: str | None = None) -> None:
        """Load recipe + warm models in background; emits recipe_changed / recipe_failed."""
        self.busy_changed.emit(True)

        def work():
            try:
                recipe = self.ctx.load_recipe(name)
                self._attach_listener()
                self.recipe_changed.emit(recipe)
            except Exception as e:
                log.exception("recipe load failed")
                self.recipe_failed.emit(f"{type(e).__name__}: {e}")
            finally:
                self.busy_changed.emit(False)

        threading.Thread(target=work, name="recipe-loader", daemon=True).start()

    def _attach_listener(self) -> None:
        if not self._listener_attached and self.ctx.service is not None:
            self.ctx.service.add_listener(self._on_result)
            self._listener_attached = True

    def _on_result(self, result: InspectionResult, frame: Frame | None) -> None:  # worker thread
        self.result_ready.emit(result, frame.image if frame is not None else None)

    # ------------------------------------------------------------------ single / batch inspection
    def inspect_image(
        self, image: np.ndarray, context: InspectionContext | None = None, path: str | None = None
    ):
        """Non-blocking; the result arrives through ``result_ready``. Returns a Future or None."""
        if self.ctx.service is None:
            self.recipe_failed.emit("No recipe loaded")
            return None
        ctx = context or self.ctx.make_context(simulated=True)
        try:
            return self.ctx.service.submit(Frame(image, 0, "gui", path=path), ctx)
        except Exception as e:  # queue full etc.
            log.warning("submit rejected: %s", e)
            return None

    # ------------------------------------------------------------------ simulated / real line
    def start_line(self, line: str = "deeppcb", *, cycle_time_s: float = 1.0, faults: float = 0.0) -> None:
        if self.runner is not None:
            return
        self.line_state_changed.emit("STARTING")

        def work():
            from app.cli import make_line_source
            from app.services.line_runner import LineRunner

            try:
                recipe_name, source = make_line_source(line, loop=True, faults=faults)
                if self.ctx.recipe is None or self.ctx.recipe.name != recipe_name:
                    recipe = self.ctx.load_recipe(recipe_name)
                    self.recipe_changed.emit(recipe)
                self._attach_listener()
                runner = LineRunner(self.ctx, source, cycle_time_s=cycle_time_s)
                runner.start()
                with self._lock:
                    self.runner, self.line_name = runner, line
                self.line_state_changed.emit("RUNNING")
            except BaseException as e:
                log.exception("line start failed")
                self.line_state_changed.emit(f"ERROR: {type(e).__name__}: {e}")

        threading.Thread(target=work, name="line-starter", daemon=True).start()

    def stop_line(self) -> None:
        with self._lock:
            runner, self.runner = self.runner, None
        if runner is None:
            return

        def work():
            try:
                runner.stop()
            finally:
                self.line_state_changed.emit("STOPPED")

        threading.Thread(target=work, name="line-stopper", daemon=True).start()

    @property
    def simulator(self):
        r = self.runner
        return r.simulator if r is not None else None

    # ------------------------------------------------------------------ stats
    def snapshot(self) -> dict[str, Any]:
        svc = self.ctx.service
        r = self.runner
        line = None
        if r is not None:
            try:
                line = r.stats()
            except Exception as e:
                line = {"error": str(e)}
        return {
            "service": svc.stats() if svc else None,
            "line": line,
            "line_name": self.line_name,
            "inspectors": [s.__dict__ for s in self.ctx.inspector_status],
            "recipe": f"{self.ctx.recipe.name} v{self.ctx.recipe.version}" if self.ctx.recipe else None,
            "plc_mode": self.ctx.config.plc.mode,
            "camera_kind": self.ctx.config.camera.kind,
        }

    def _emit_stats(self) -> None:
        try:
            self.stats_updated.emit(self.snapshot())
        except Exception:
            log.exception("stats snapshot failed")

    def shutdown(self) -> None:
        self._timer.stop()
        r, self.runner = self.runner, None
        if r is not None:
            r.stop()
        self.ctx.close()
