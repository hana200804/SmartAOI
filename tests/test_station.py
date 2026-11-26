"""End-to-end PLC and station handshake, timeout and recovery tests."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from threading import Event

import pytest

from core.errors import ErrorCode
from industrial.plc.client import PlcClient
from industrial.plc.register_map import PlcAlarm, Reg, ResultCode, StatusBits
from industrial.plc.station import StationController, StationEvent, StationResult, StationState
from industrial.simulator.plc_simulator import PlcSimulator


@pytest.fixture
def line() -> Iterator[Callable[..., tuple[PlcSimulator, PlcClient, StationController]]]:
    running: list[tuple[PlcSimulator, PlcClient, StationController]] = []

    def start(
        inspect: Callable[[int], StationResult],
        *,
        cycle: float = 0.035,
        timeout_ms: int = 300,
        events: list[StationEvent] | None = None,
        auto_start_line: bool = True,
    ) -> tuple[PlcSimulator, PlcClient, StationController]:
        simulator = PlcSimulator(
            port=0,
            cycle_time_s=cycle,
            inspection_timeout_ms=timeout_ms,
            heartbeat_period_ms=20,
            auto_start_line=auto_start_line,
        )
        simulator.start()
        client = PlcClient("127.0.0.1", simulator.port, 1, 0.1, simulated=True)
        observer = PlcClient("127.0.0.1", simulator.port, 1, 0.1, simulated=True)
        station = StationController(
            client, inspect, poll_ms=5, heartbeat_period_ms=20, heartbeat_timeout_ms=100
        )
        running.append((simulator, observer, station))
        if events is not None:
            station.on_event(events.append)
        station.start()
        return simulator, observer, station

    yield start
    for simulator, observer, station in reversed(running):
        station.stop()
        observer.close()
        simulator.stop()


def _wait_for(predicate: Callable[[], bool], timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for the PLC handshake")
        time.sleep(0.005)


def test_twenty_four_parts_are_handled_once_and_sent_to_matching_bins(line: Callable) -> None:
    calls: list[int] = []
    bins = [ResultCode.PASS, ResultCode.FAIL, ResultCode.REVIEW]

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        if part_id == 24:
            observer.write(Reg.PLC_MODE, 1)
        return StationResult(bins[(part_id - 1) % len(bins)], ErrorCode.NONE, 1)

    sim, observer, station = line(inspect, auto_start_line=False)
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: sim.stats()["review"] == 8)
    assert calls == list(range(1, 25))
    stats = sim.stats()
    assert [stats[key] for key in ("parts_sent", "pass", "fail", "review", "timeouts")] == [24, 8, 8, 8, 0]
    assert station.stats()["handled"] == 24
    assert station.stats()["duplicates"] == 0
    assert station.stats()["last_part_id"] == 24


def test_replayed_part_republishes_without_reinspection(line: Callable) -> None:
    calls = []
    events: list[StationEvent] = []

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        return StationResult(ResultCode.PASS, ErrorCode.NONE, 0)

    sim, observer, station = line(inspect, cycle=0.25, events=events)
    _wait_for(lambda: sim.stats()["pass"] == 1)
    sim.inject_duplicate_trigger()
    _wait_for(lambda: station.stats()["duplicates"] == 1)
    observer.write(Reg.PLC_MODE, 1)

    def handshake_finished() -> bool:
        words = observer.read_block(Reg.PLC_TRIGGER, Reg.PLC_RESULT_ACK - Reg.PLC_TRIGGER + 1)
        return words[0] == words[-1] == 0 and words[int(Reg.VIS_STATUS - Reg.PLC_TRIGGER)] == StatusBits.READY

    _wait_for(handshake_finished)
    assert calls == [1]
    assert sim.stats()["parts_sent"] == sim.stats()["pass"] == 1
    assert any(event["code"] == ErrorCode.DUPLICATE_TRIGGER and event["simulated"] for event in events)


@pytest.mark.parametrize("raises", [True, False])
def test_failed_inspection_is_review_with_error(line: Callable, raises: bool) -> None:
    def inspect(part_id: int) -> StationResult:
        if raises:
            raise RuntimeError("inspection failed")
        return StationResult(ResultCode.PASS, ErrorCode.CAMERA_TIMEOUT, 1)

    sim, observer, station = line(inspect, cycle=0.1)
    _wait_for(lambda: sim.stats()["review"] >= 1)
    assert sim.stats()["pass"] == 0
    assert observer.read(Reg.VIS_ERROR_CODE) == (ErrorCode.INTERNAL if raises else ErrorCode.CAMERA_TIMEOUT)
    assert station.stats()["errors"] >= 1


def test_plc_times_out_and_never_accepts_a_late_pass(line: Callable) -> None:
    started, release = Event(), Event()
    events: list[StationEvent] = []

    def inspect(part_id: int) -> StationResult:
        if part_id == 1:
            started.set()
            release.wait(2)
        return StationResult(ResultCode.PASS, ErrorCode.NONE, 1)

    sim, observer, station = line(inspect, cycle=0.08, timeout_ms=120, events=events)
    try:
        assert started.wait(1)
        observer.write(Reg.PLC_MODE, 1)
        heartbeat = observer.read(Reg.VIS_HEARTBEAT)
        _wait_for(lambda: observer.read(Reg.PLC_ALARM) == PlcAlarm.INSPECTION_TIMEOUT)
        stats = sim.stats()
        assert stats["parts_sent"] == stats["timeouts"] == stats["fail"] == 1
        assert stats["pass"] == 0
        assert observer.read(Reg.VIS_HEARTBEAT) != heartbeat
    finally:
        release.set()

    _wait_for(lambda: station.stats()["handled"] == 1)
    assert not observer.read(Reg.VIS_STATUS) & StatusBits.COMPLETE
    assert observer.read(Reg.VIS_RESULT) == ResultCode.NONE
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: sim.stats()["pass"] >= 1)
    _wait_for(lambda: any(event.get("kind") == "result_acknowledged" for event in events))
    assert not any(event.get("kind") == "result_acknowledged" and event["part_id"] == 1 for event in events)


def test_station_recovers_after_simulator_restarts_on_same_port(line: Callable) -> None:
    calls: list[int] = []
    events: list[StationEvent] = []

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        return StationResult(ResultCode.PASS, ErrorCode.NONE, 1)

    sim, _, station = line(inspect, events=events)
    _wait_for(lambda: sim.stats()["pass"] >= 2)
    station.start()
    original_port = sim.port
    sim.stop()
    _wait_for(lambda: station.state == StationState.DISCONNECTED)
    completed_before_restart = sim.stats()["pass"]
    sim.start()
    assert sim.port == original_port
    _wait_for(lambda: sim.stats()["pass"] >= completed_before_restart + 2)
    assert len(calls) == len(set(calls))
    assert any(event["state"] == StationState.DISCONNECTED for event in events)
    station.stop()
    station.stop()
    assert station.state == StationState.STOPPED


def test_reconnect_with_reset_part_counter_inspects_new_unit(line: Callable) -> None:
    calls: list[int] = []

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        if len(calls) in {3, 4}:
            observer.write(Reg.PLC_MODE, 1)
        result = ResultCode.PASS if len(calls) <= 3 else ResultCode.FAIL
        return StationResult(result, ErrorCode.NONE, 1)

    sim, observer, station = line(inspect, auto_start_line=False)
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: sim.stats()["pass"] == 3)
    assert calls == [1, 2, 3]
    sim.stop()
    observer.close()
    _wait_for(lambda: station.state == StationState.DISCONNECTED)

    rebooted = PlcSimulator(port=sim.port, cycle_time_s=0.05, heartbeat_period_ms=20, auto_start_line=False)
    rebooted.start()
    try:
        _wait_for(lambda: station.state == StationState.READY)
        observer.write(Reg.PLC_MODE, 0)
        _wait_for(lambda: rebooted.stats()["pass"] + rebooted.stats()["fail"] >= 1)
        assert calls == [1, 2, 3, 1]
        assert rebooted.stats()["pass"] == 0 and rebooted.stats()["fail"] == 1
    finally:
        rebooted.stop()


@pytest.mark.parametrize("session_break", ["heartbeat", "connection", "station_restart"])
def test_session_break_requires_a_fresh_inspection_for_same_id(line: Callable, session_break: str) -> None:
    calls: list[int] = []

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        observer.write(Reg.PLC_MODE, 1)
        return StationResult(ResultCode.PASS, ErrorCode.NONE, 1)

    sim, observer, station = line(inspect, cycle=0.12, auto_start_line=False)
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: sim.stats()["pass"] == 1)
    if session_break == "heartbeat":
        sim.pause_heartbeat(0.3)
        _wait_for(lambda: station.state == StationState.PLC_LOST)
        _wait_for(lambda: station.state == StationState.READY)
    elif session_break == "connection":
        station.client.close()
    else:
        station.stop()
        station.start()
        _wait_for(lambda: station.state == StationState.READY)

    sim.inject_duplicate_trigger()
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: len(calls) >= 2 or station.stats()["duplicates"] > 0)
    assert calls == [1, 1]
    assert station.stats()["duplicates"] == 0


def test_result_from_pending_inspection_cannot_cross_a_session_break(line: Callable) -> None:
    started, release = Event(), Event()
    calls: list[int] = []

    def inspect(part_id: int) -> StationResult:
        calls.append(part_id)
        if len(calls) == 1:
            started.set()
            release.wait(2)
            return StationResult(ResultCode.PASS, ErrorCode.NONE, 1)
        observer.write(Reg.PLC_MODE, 1)
        return StationResult(ResultCode.FAIL, ErrorCode.NONE, 1)

    sim, observer, station = line(inspect, timeout_ms=1200, auto_start_line=False)
    observer.write(Reg.PLC_MODE, 0)
    try:
        assert started.wait(1)
        sim.pause_heartbeat(0.3)
        _wait_for(lambda: station.state == StationState.PLC_LOST)
        _wait_for(lambda: station.state == StationState.BUSY)
    finally:
        release.set()

    _wait_for(lambda: sim.stats()["pass"] + sim.stats()["fail"] + sim.stats()["review"] >= 1)
    assert calls == [1, 1]
    assert sim.stats()["fail"] == 1 and sim.stats()["pass"] == 0


def test_stuck_complete_for_an_old_part_does_not_block_conveyor(line: Callable) -> None:
    sim, observer, station = line(
        lambda part_id: StationResult(ResultCode.PASS, ErrorCode.NONE, 1),
        cycle=0.03,
        timeout_ms=60,
        auto_start_line=False,
    )
    station.stop()
    observer.write_result(100, ResultCode.PASS, ErrorCode.NONE, 1)
    observer.write(Reg.PLC_MODE, 0)
    _wait_for(lambda: sim.stats()["timeouts"] >= 2)
    assert sim.stats()["pass"] == 0


def test_station_detects_plc_heartbeat_loss_and_recovers(line: Callable) -> None:
    sim, observer, station = line(
        lambda part_id: StationResult(ResultCode.PASS, ErrorCode.NONE, 1), auto_start_line=False
    )
    _wait_for(lambda: station.state == StationState.READY)
    sim.pause_heartbeat(0.3)
    _wait_for(lambda: station.state == StationState.PLC_LOST)
    _wait_for(lambda: observer.read(Reg.VIS_STATUS) == StatusBits.ERROR)
    _wait_for(lambda: station.state == StationState.READY)
