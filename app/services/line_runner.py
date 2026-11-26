"""Automatic inspection line: PLC trigger -> grab -> inspect -> result back to PLC.

In ``sim`` mode a local ``PlcSimulator`` plays the PLC + conveyor and a
``DatasetConveyorSource`` plays the camera. Everything is labeled simulated.
In ``real`` mode the same code talks to a real PLC (only when the config sets
``allow_real_device: true``) and needs a real camera source.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from app.services.app_context import AppContext
from core.errors import CameraError, ErrorCode, SmartAOIError
from core.models import InspectionResult, Verdict
from industrial.camera.base import CameraSource
from industrial.plc.client import PlcClient
from industrial.plc.register_map import ResultCode
from industrial.plc.station import StationController, StationResult

log = logging.getLogger(__name__)

VERDICT_TO_PLC = {
    Verdict.PASS: ResultCode.PASS,
    Verdict.FAIL: ResultCode.FAIL,
    Verdict.REVIEW: ResultCode.REVIEW,
}


class LineRunner:
    def __init__(
        self,
        ctx: AppContext,
        source: CameraSource,
        *,
        cycle_time_s: float = 1.5,
        grab_timeout_s: float | None = None,
        inspect_timeout_s: float = 10.0,
        on_unit: Callable[[InspectionResult], None] | None = None,
    ):
        self.ctx = ctx
        self.source = source
        self.cfg = ctx.config.plc
        self.cycle_time_s = cycle_time_s
        self.grab_timeout_s = grab_timeout_s or ctx.config.camera.timeout_s
        self.inspect_timeout_s = inspect_timeout_s
        self.on_unit = on_unit
        self.simulator = None
        self.client: PlcClient | None = None
        self.station: StationController | None = None
        self._source_lock = threading.Lock()
        # In-flight bookkeeping: stop() must not return while a unit is still being inspected,
        # otherwise a unit is recorded after the line reported "stopped".
        self._idle = threading.Condition()
        self._in_flight = 0
        self._stopping = False
        self.units = 0
        self.end_of_stream = False

    @property
    def simulated(self) -> bool:
        return self.cfg.mode == "sim"

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.ctx.service is None:
            self.ctx.load_recipe()
        if self.simulated:
            from industrial.simulator.plc_simulator import PlcSimulator

            self.simulator = PlcSimulator(
                host=self.cfg.host,
                port=self.cfg.port,
                cycle_time_s=self.cycle_time_s,
                inspection_timeout_ms=self.cfg.inspection_timeout_ms,
            )
            self.simulator.start()
        self.client = PlcClient(
            self.cfg.host,
            self.cfg.port,
            self.cfg.unit_id,
            timeout_s=max(0.2, self.cfg.poll_ms / 1000 * 10),
            simulated=self.simulated,
            allow_real_device=self.cfg.allow_real_device,
        )
        self.source.open()
        self.station = StationController(
            self.client,
            self._inspect_part,
            poll_ms=self.cfg.poll_ms,
            heartbeat_timeout_ms=self.cfg.heartbeat_timeout_ms,
        )
        self.station.on_event(self._on_station_event)
        self.station.start()
        mode = "SIMULATED" if self.simulated else "REAL DEVICE"
        self.ctx.log_event("INFO", "plc", "LINE_STARTED", f"{mode} line on {self.cfg.host}:{self.cfg.port}")

    def stop(self) -> None:
        with self._idle:
            self._stopping = True
        if self.station is not None:
            self.station.stop()  # no new triggers are accepted from here on
        deadline = self.grab_timeout_s + self.inspect_timeout_s + 1.0
        with self._idle:
            if not self._idle.wait_for(lambda: self._in_flight == 0, timeout=deadline):
                log.error("line stop: %d unit(s) still in flight after %.1fs", self._in_flight, deadline)
        if self.simulator is not None:
            self.simulator.stop()
        try:
            self.source.close()
        except Exception:
            log.exception("source close failed")
        if self.client is not None:
            self.client.close()
        self.ctx.log_event("INFO", "plc", "LINE_STOPPED", f"units={self.units}")

    def stats(self) -> dict:
        return {
            "units": self.units,
            "simulated": self.simulated,
            "station_state": self.station.state.value if self.station else "STOPPED",
            "station": self.station.stats() if self.station else {},
            "plc": self.simulator.stats() if self.simulator else {},
            "camera_state": self.source.state.value,
            "service": self.ctx.service.stats() if self.ctx.service else {},
        }

    # ------------------------------------------------------------------ station callback (station thread)
    def _inspect_part(self, part_id: int) -> StationResult:
        with self._idle:
            if self._stopping:  # line is stopping: do not start a new unit, PLC routes it to reject
                raise RuntimeError("line stopping")
            self._in_flight += 1
        try:
            return self._inspect_part_locked(part_id)
        finally:
            with self._idle:
                self._in_flight -= 1
                self._idle.notify_all()

    def _inspect_part_locked(self, part_id: int) -> StationResult:
        svc = self.ctx.service
        assert svc is not None
        frame = None
        error: BaseException | None = None
        with self._source_lock:
            try:
                frame = self.source.grab(self.grab_timeout_s)
                if frame is None:
                    self.end_of_stream = True
                    error = CameraError("end of image stream", ErrorCode.CAMERA_DISCONNECTED)
            except SmartAOIError as e:
                error = e
            except Exception as e:  # unexpected adapter bug: still fail safe
                log.exception("camera grab crashed")
                error = CameraError(f"{type(e).__name__}: {e}")
        meta = frame.metadata if frame is not None else {}
        context = self.ctx.make_context(
            serial_number=meta.get("serial_number"),
            part_id=part_id,
            fov_id=meta.get("fov_id"),
            product_code=meta.get("product_code"),
            simulated=self.simulated or bool(meta.get("simulated", False)),
        )
        if error is not None:
            self.ctx.log_event("ERROR", "camera", getattr(error, "code", ErrorCode.INTERNAL), str(error))
            result = svc.submit_acquisition_error(context, error).result(timeout=self.inspect_timeout_s)
        else:
            result = svc.inspect_sync(frame, context, timeout_s=self.inspect_timeout_s)
        self.units += 1
        if self.on_unit:
            try:
                self.on_unit(result)
            except Exception:
                log.exception("on_unit callback failed")
        return StationResult(
            VERDICT_TO_PLC[result.verdict], int(result.error_code), int(min(result.total_ms, 65535))
        )

    def _on_station_event(self, event) -> None:
        code = event.get("code", 0) if isinstance(event, dict) else 0
        msg = event.get("message", str(event)) if isinstance(event, dict) else str(event)
        self.ctx.log_event(
            "WARNING" if code else "INFO",
            "plc",
            code,
            f"{msg} part={event.get('part_id') if isinstance(event, dict) else ''}",
        )
