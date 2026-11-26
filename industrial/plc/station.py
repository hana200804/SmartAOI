"""Run the vision side of the PLC trigger and result handshake."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum
from threading import Event, Lock, Thread, current_thread
from typing import Literal, NotRequired, TypedDict

from core.errors import ErrorCode, PLCError
from industrial.plc.client import PlcClient
from industrial.plc.register_map import Reg, ResultCode, StatusBits, join_u32

logger = logging.getLogger(__name__)


class StationState(str, Enum):
    IDLE = "IDLE"
    READY = "READY"
    BUSY = "BUSY"
    PLC_LOST = "PLC_LOST"
    DISCONNECTED = "DISCONNECTED"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class StationResult:
    result: ResultCode
    error_code: int
    inspect_ms: int


class StationEvent(TypedDict):
    state: StationState
    code: int
    message: str
    part_id: int | None
    simulated: bool
    timestamp: float
    kind: NotRequired[Literal["result_acknowledged"]]


@dataclass
class _Inspection:
    part_id: int
    epoch: int
    started: float
    result: Future[StationResult]
    fault: ErrorCode = ErrorCode.NONE


class StationController:
    """Poll the PLC even when an inspection callback is still running."""

    def __init__(
        self,
        client: PlcClient,
        inspect_fn: Callable[[int], StationResult],
        poll_ms: int = 20,
        heartbeat_period_ms: int = 200,
        heartbeat_timeout_ms: int = 2000,
        dedupe_window: int = 64,
    ) -> None:
        if min(poll_ms, heartbeat_period_ms, heartbeat_timeout_ms, dedupe_window) <= 0:
            raise ValueError("Station timing and dedupe window must be positive")
        self.client, self._inspect_fn = client, inspect_fn
        self._poll_period = poll_ms / 1000
        self._heartbeat_period = heartbeat_period_ms / 1000
        self._heartbeat_timeout = heartbeat_timeout_ms / 1000
        self._dedupe_window = dedupe_window
        self._callbacks: list[Callable[[StationEvent], None]] = []
        self._recent: OrderedDict[int, StationResult] = OrderedDict()
        self._epoch = 0
        self._connection_epoch = 0
        self._job: _Inspection | None = None
        self._trigger_part: int | None = None
        self._last_trigger_part: int | None = None
        self._accepted = self._sent = False
        self._peer_heartbeat: int | None = None
        self._peer_changed = self._next_heartbeat = 0.0
        self._heartbeat = 0
        self._state = StationState.IDLE
        self._stats: dict[str, int | float | None] = {
            "handled": 0,
            "duplicates": 0,
            "errors": 0,
            "last_part_id": None,
            "last_cycle_ms": 0.0,
        }
        self._lock = Lock()
        self._lifecycle = Lock()
        self._stop = Event()
        self._thread: Thread | None = None

    @property
    def state(self) -> StationState:
        with self._lock:
            return self._state

    def stats(self) -> dict[str, int | float | None]:
        with self._lock:
            return self._stats.copy()

    def on_event(self, callback: Callable[[StationEvent], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def start(self) -> None:
        with self._lifecycle:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._reset_session(ErrorCode.PLC_DISCONNECTED)
            self._peer_heartbeat = None
            self._next_heartbeat = 0.0
            self._thread = Thread(target=self._run, name="plc-station", daemon=True)
            self._thread.start()

    def stop(self, join_timeout_s: float = 2.0) -> None:
        with self._lifecycle:
            self._stop.set()
            thread = self._thread
            if thread is None:
                with self._lock:
                    self._state = StationState.STOPPED
        if thread is not None and thread is not current_thread():
            thread.join(join_timeout_s)

    def _emit(
        self,
        code: int,
        message: str,
        part_id: int | None,
        *,
        kind: Literal["result_acknowledged"] | None = None,
    ) -> None:
        with self._lock:
            callbacks = self._callbacks.copy()
            event = StationEvent(
                state=self._state,
                code=code,
                message=message,
                part_id=part_id,
                simulated=self.client.simulated,
                timestamp=time.time(),
            )
            if kind is not None:
                event["kind"] = kind
        logger.log(
            logging.WARNING if code else logging.DEBUG,
            "%s (code=%d, part_id=%s, simulated=%s)",
            message,
            code,
            part_id,
            self.client.simulated,
        )
        for callback in callbacks:
            try:
                callback(event.copy())
            except Exception:
                logger.exception("Station event callback failed")

    def _change_state(self, state: StationState, code: int = ErrorCode.NONE, message: str = "") -> None:
        with self._lock:
            if state == self._state:
                return
            self._state = state
            if code:
                self._stats["errors"] += 1
        self._emit(code, message or f"Station state: {state.value}", self._trigger_part)

    def _inspect(self, job: _Inspection) -> None:
        try:
            result = self._inspect_fn(job.part_id)
            if (
                not isinstance(result, StationResult)
                or result.result not in (ResultCode.PASS, ResultCode.FAIL, ResultCode.REVIEW)
                or not isinstance(result.error_code, int)
                or not 0 <= result.error_code <= 65535
                or not isinstance(result.inspect_ms, int)
                or result.inspect_ms < 0
            ):
                raise ValueError("Invalid StationResult from inspect_fn")
            if result.result == ResultCode.PASS and result.error_code:
                result = StationResult(ResultCode.REVIEW, result.error_code, result.inspect_ms)
        except Exception:
            logger.exception(
                "Inspection failed (part_id=%d, simulated=%s)", job.part_id, self.client.simulated
            )
            result = StationResult(
                ResultCode.REVIEW, ErrorCode.INTERNAL, int((time.monotonic() - job.started) * 1000)
            )
        job.result.set_result(result)

    def _collect_inspection(self) -> None:
        job = self._job
        if job is None or not job.result.done():
            return
        result = job.result.result()
        if job.fault:
            result = StationResult(ResultCode.REVIEW, job.fault, result.inspect_ms)
        if job.epoch == self._epoch and job.part_id == self._last_trigger_part:
            self._recent[job.part_id] = result
            if len(self._recent) > self._dedupe_window:
                self._recent.popitem(last=False)
        self._job = None
        with self._lock:
            self._stats["handled"] += 1
            self._stats["last_part_id"] = job.part_id
            self._stats["last_cycle_ms"] = (time.monotonic() - job.started) * 1000
            self._stats["errors"] += int(bool(result.error_code))
        if result.error_code:
            self._emit(result.error_code, "Inspection finished with an error", job.part_id)

    def _reset_session(self, code: ErrorCode) -> None:
        self._epoch += 1
        if self._job is not None:
            self._job.fault = code
        self._recent.clear()
        self._trigger_part = self._last_trigger_part = None
        self._accepted = self._sent = False

    def _write_status(self, registers: list[int], status: StatusBits) -> None:
        if registers[Reg.VIS_STATUS] != status or registers[Reg.VIS_RESULT] != ResultCode.NONE:
            self.client.write_many({Reg.VIS_STATUS: status, Reg.VIS_RESULT: ResultCode.NONE})

    def _duplicate(self, part_id: int) -> None:
        with self._lock:
            self._stats["duplicates"] += 1
        self._emit(ErrorCode.DUPLICATE_TRIGGER, "DUPLICATE_TRIGGER", part_id)

    def _poll(self) -> None:
        before = self.client.connection_epoch
        registers = self.client.read_block(Reg.PLC_HEARTBEAT, Reg.PLC_MODE + 1)
        connection_epoch = self.client.connection_epoch
        if connection_epoch != self._connection_epoch:
            self._reset_session(ErrorCode.PLC_DISCONNECTED)
            self._connection_epoch = connection_epoch
        if before != connection_epoch:
            # The registers may have been read from the previous socket.
            return
        now = time.monotonic()
        if registers[Reg.PLC_HEARTBEAT] != self._peer_heartbeat:
            self._peer_heartbeat = registers[Reg.PLC_HEARTBEAT]
            self._peer_changed = now
        if now >= self._next_heartbeat:
            self._heartbeat = (self._heartbeat + 1) & 0xFFFF
            self.client.write(Reg.VIS_HEARTBEAT, self._heartbeat)
            self._next_heartbeat = now + self._heartbeat_period

        if now - self._peer_changed > self._heartbeat_timeout:
            if self.state != StationState.PLC_LOST:
                self._reset_session(ErrorCode.PLC_TIMEOUT)
                self._change_state(
                    StationState.PLC_LOST, ErrorCode.PLC_TIMEOUT, "PLC heartbeat stopped changing"
                )
            self._collect_inspection()
            self._write_status(registers, StatusBits.ERROR)
            return

        acknowledged_part = None
        if (
            self._sent
            and registers[Reg.PLC_RESULT_ACK] == 1
            and registers[Reg.VIS_STATUS] & StatusBits.COMPLETE
            and self._trigger_part == join_u32(registers[Reg.PART_ID_LO], registers[Reg.PART_ID_HI])
            and self._trigger_part == join_u32(registers[Reg.ACK_PART_ID_LO], registers[Reg.ACK_PART_ID_HI])
        ):
            acknowledged_part = self._trigger_part

        part_id = None
        if registers[Reg.PLC_TRIGGER] == 1 and registers[Reg.PLC_RESULT_ACK] == 0:
            part_id = join_u32(registers[Reg.PART_ID_LO], registers[Reg.PART_ID_HI])
            if part_id != self._last_trigger_part:
                self._recent.pop(part_id, None)
                self._last_trigger_part = part_id
        if part_id != self._trigger_part:
            self._trigger_part = part_id
            self._accepted = self._sent = False
        if self._job is not None and self._job.part_id != part_id and not self._job.fault:
            self._job.fault = ErrorCode.PLC_TIMEOUT

        self._collect_inspection()
        if self._stop.is_set():
            return
        available_status = StatusBits.BUSY if self._job is not None else StatusBits.READY
        available_state = StationState.BUSY if self._job is not None else StationState.READY
        if part_id is None or (registers[Reg.PLC_MODE] != 0 and not self._accepted):
            self._write_status(registers, available_status)
            if acknowledged_part is not None:
                self._emit(
                    ErrorCode.NONE, "PLC acknowledged result", acknowledged_part, kind="result_acknowledged"
                )
            self._change_state(available_state)
            return

        if self._sent:
            return
        if self._job is not None:
            if self._job.epoch == self._epoch and self._job.part_id == part_id and not self._accepted:
                self._duplicate(part_id)
                self._accepted = True
            self._write_status(registers, StatusBits.BUSY)
            self._change_state(StationState.BUSY)
            return

        if (cached := self._recent.get(part_id)) is not None:
            if not self._accepted:
                self._duplicate(part_id)
                self._recent.move_to_end(part_id)
                self._accepted = True
            if self._stop.is_set():
                return
            self.client.write_result(
                part_id,
                cached.result,
                cached.error_code,
                cached.inspect_ms,
                connection_epoch=connection_epoch,
            )
            self._sent = True
            self._change_state(StationState.READY)
            return

        self._write_status(registers, StatusBits.BUSY)
        self._job = _Inspection(part_id, self._epoch, now, Future())
        self._accepted = True
        Thread(target=self._inspect, args=(self._job,), name="station-inspection", daemon=True).start()
        self._change_state(StationState.BUSY)

    def _run(self) -> None:
        delay = 0.05
        try:
            while not self._stop.is_set():
                try:
                    self._poll()
                except PLCError as exc:
                    if self.state != StationState.DISCONNECTED:
                        self._reset_session(exc.code)
                    self.client.close()
                    self._next_heartbeat = 0.0
                    self._change_state(StationState.DISCONNECTED, exc.code, str(exc))
                    self._stop.wait(delay)
                    delay = min(delay * 2, 1.0)
                    continue
                delay = 0.05
                self._stop.wait(self._poll_period)
        finally:
            self._reset_session(ErrorCode.PLC_DISCONNECTED)
            self.client.close()
            self._change_state(StationState.STOPPED)
