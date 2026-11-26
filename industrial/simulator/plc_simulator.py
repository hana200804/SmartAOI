"""Simulated PLC and conveyor exposed through an async Modbus TCP server."""

from __future__ import annotations

import asyncio
import logging
import time
from threading import Event, Lock, Thread

from pymodbus.server import ModbusTcpServer
from pymodbus.simulator import DataType, SimData, SimDevice

from industrial.plc.register_map import (
    DEFAULT_SIM_HOST,
    DEFAULT_SIM_PORT,
    DEFAULT_UNIT_ID,
    REGISTER_COUNT,
    PlcAlarm,
    Reg,
    ResultCode,
    StatusBits,
    join_u32,
    split_u32,
)

logger = logging.getLogger(__name__)


class PlcSimulator:
    """One simulated line, with cumulative counters and part IDs across restarts."""

    simulated = True

    def __init__(
        self,
        host: str = DEFAULT_SIM_HOST,
        port: int = DEFAULT_SIM_PORT,
        cycle_time_s: float = 1.5,
        inspection_timeout_ms: int = 5000,
        heartbeat_period_ms: int = 200,
        auto_start_line: bool = True,
    ) -> None:
        if (
            not 0 <= port <= 65535
            or not cycle_time_s > 0
            or min(inspection_timeout_ms, heartbeat_period_ms) <= 0
        ):
            raise ValueError("Invalid simulator timing or port")
        self.host, self.port = host, port
        self._cycle = cycle_time_s
        self._inspection_timeout = inspection_timeout_ms / 1000
        self._heartbeat_period = heartbeat_period_ms / 1000
        self._tick = min(0.01, self._cycle / 4, self._heartbeat_period / 4, self._inspection_timeout / 4)
        self._auto_start = auto_start_line
        self._lifecycle = Lock()
        self._lock = Lock()
        self._ready = Event()
        self._stop = Event()
        self._duplicate = Event()
        self._pause_until = 0.0
        self._thread: Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: ModbusTcpServer | None = None
        self._failure: Exception | None = None
        self._stats: dict[str, int | float] = {
            "parts_sent": 0,
            "pass": 0,
            "fail": 0,
            "review": 0,
            "timeouts": 0,
            "alarms": 0,
            "last_part_id": 0,
            "cycle_ms": 0.0,
        }

    def start(self) -> None:
        with self._lifecycle:
            if self._thread is not None and self._thread.is_alive():
                return
            self._ready.clear()
            self._stop.clear()
            self._duplicate.clear()
            self._failure = None
            with self._lock:
                self._pause_until = 0.0
            self._thread = Thread(target=self._serve, name="plc-simulator", daemon=True)
            self._thread.start()
            if not self._ready.wait(5):
                self._stop.set()
                raise RuntimeError("SIMULATED PLC did not start before the deadline")
            if self._failure is not None:
                self._thread.join(timeout=5)
                raise RuntimeError(
                    f"Cannot start SIMULATED PLC at {self.host}:{self.port}"
                ) from self._failure

    def stop(self) -> None:
        with self._lifecycle:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=5)
                if self._thread.is_alive():
                    raise RuntimeError("SIMULATED PLC did not shut down before the deadline")

    def stats(self) -> dict[str, int | float]:
        with self._lock:
            return self._stats.copy()

    def inject_duplicate_trigger(self) -> None:
        """Replay the last issued part at the next idle cycle."""
        self._duplicate.set()

    def pause_heartbeat(self, seconds: float) -> None:
        if not seconds >= 0:
            raise ValueError("Heartbeat pause must be nonnegative")
        with self._lock:
            self._pause_until = time.monotonic() + seconds

    def drop_connections(self) -> None:
        """Close current TCP sessions while leaving the PLC available for reconnect."""
        with self._lifecycle:
            loop, server = self._loop, self._server
            if loop is not None and server is not None:

                def disconnect() -> None:
                    for connection in tuple(server.active_connections.values()):
                        connection.close()

                loop.call_soon_threadsafe(disconnect)

    def _serve(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            self._failure = exc
            logger.exception("SIMULATED PLC server failed")
        finally:
            self._ready.set()

    async def _run(self) -> None:
        device = SimDevice(DEFAULT_UNIT_ID, SimData(0, count=REGISTER_COUNT, datatype=DataType.REGISTERS))
        server = ModbusTcpServer(device, address=(self.host, self.port))
        self._loop, self._server = asyncio.get_running_loop(), server
        try:
            await server.async_setValues(DEFAULT_UNIT_ID, 16, Reg.PLC_MODE, [int(not self._auto_start)])
            await server.serve_forever(background=True)
            if self.port == 0:
                self.port = server.transport.sockets[0].getsockname()[1]
            logger.info("SIMULATED PLC and conveyor listening at %s:%d", self.host, self.port)
            self._ready.set()
            await self._conveyor(server)
        finally:
            await server.shutdown()
            self._loop = self._server = None
            logger.info("SIMULATED PLC stopped")

    async def _conveyor(self, server: ModbusTcpServer) -> None:
        async def write(reg: Reg, *words: int) -> None:
            await server.async_setValues(DEFAULT_UNIT_ID, 16, reg, list(words))

        now = time.monotonic()
        next_part = now + self._cycle
        next_heartbeat = now
        last_vis_heartbeat = 0
        vis_changed = now
        heartbeat = 0
        display_alarm = PlcAlarm.NONE
        timed_out = False
        last_part = int(self.stats()["last_part_id"])
        phase = "idle"
        duplicate = False
        triggered_at = now
        ack_deadline = now
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                registers = await server.async_getValues(DEFAULT_UNIT_ID, 3, 0, Reg.RECIPE_ID + 1)
                with self._lock:
                    paused = now < self._pause_until
                if now >= next_heartbeat:
                    next_heartbeat = now + self._heartbeat_period
                    if not paused:
                        heartbeat = (heartbeat + 1) & 0xFFFF
                        await write(Reg.PLC_HEARTBEAT, heartbeat)

                if registers[Reg.VIS_HEARTBEAT] != last_vis_heartbeat:
                    last_vis_heartbeat = registers[Reg.VIS_HEARTBEAT]
                    vis_changed = now
                vision_lost = now - vis_changed > max(0.25, 4 * self._heartbeat_period)
                complete = bool(registers[Reg.VIS_STATUS] & StatusBits.COMPLETE)

                if phase == "triggered":
                    matching = (
                        join_u32(registers[Reg.ACK_PART_ID_LO], registers[Reg.ACK_PART_ID_HI]) == last_part
                    )
                    expired = now - triggered_at >= self._inspection_timeout
                    if expired or (complete and matching):
                        if not duplicate:
                            timed_out = expired
                            result = registers[Reg.VIS_RESULT]
                            unsafe_pass = vision_lost or registers[Reg.VIS_ERROR_CODE] != 0
                            bin_name = "fail"
                            if not expired:
                                if result == ResultCode.REVIEW:
                                    bin_name = "review"
                                elif result == ResultCode.PASS and not unsafe_pass:
                                    bin_name = "pass"
                            with self._lock:
                                self._stats[bin_name] += 1
                                self._stats["timeouts"] += int(expired)
                                self._stats["cycle_ms"] = (now - triggered_at) * 1000
                        if expired:
                            logger.warning("SIMULATED PLC inspection deadline expired for part %d", last_part)
                        await write(Reg.PLC_TRIGGER, 0)
                        await write(Reg.PLC_RESULT_ACK, 1)
                        ack_deadline = now + self._inspection_timeout
                        phase = "ack"
                elif phase == "ack":
                    if not complete or now >= ack_deadline:
                        if complete:
                            timed_out = True
                            logger.warning("SIMULATED PLC waited too long for COMPLETE to clear")
                        await write(Reg.PLC_RESULT_ACK, 0)
                        phase = "idle"
                elif registers[Reg.PLC_MODE] == 0:
                    replay = not complete and self._duplicate.is_set() and self._stats["parts_sent"] > 0
                    if replay or now >= next_part:
                        duplicate = replay
                        if replay:
                            self._duplicate.clear()
                        else:
                            last_part = (last_part + 1) & 0xFFFFFFFF
                            with self._lock:
                                self._stats["last_part_id"] = last_part
                                self._stats["parts_sent"] += 1
                            next_part = now + self._cycle
                        await write(Reg.PLC_TRIGGER, 1, *split_u32(last_part))
                        triggered_at = now
                        phase = "triggered"

                alarm = PlcAlarm.NONE
                if vision_lost:
                    alarm = PlcAlarm.VISION_HEARTBEAT_LOST
                elif timed_out:
                    alarm = PlcAlarm.INSPECTION_TIMEOUT
                if alarm != display_alarm:
                    display_alarm = alarm
                    await write(Reg.PLC_ALARM, alarm)
                    if alarm != PlcAlarm.NONE:
                        with self._lock:
                            self._stats["alarms"] += 1
                        logger.warning("SIMULATED PLC alarm: %s", alarm.name)
                await asyncio.sleep(self._tick)
        finally:
            if phase == "triggered" and not duplicate:
                with self._lock:
                    self._stats["fail"] += 1
                logger.warning("SIMULATED PLC stopped with part %d pending; routed to reject", last_part)
