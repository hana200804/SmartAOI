"""Modbus client and simulator transport tests."""

from __future__ import annotations

from collections.abc import Iterator
from socketserver import BaseRequestHandler, TCPServer
from threading import Event, Thread

import pytest

from core.errors import ErrorCode, PLCError
from industrial.plc.client import PlcClient
from industrial.plc.register_map import REGISTER_COUNT, PlcAlarm, Reg, ResultCode, StatusBits
from industrial.simulator.plc_simulator import PlcSimulator


@pytest.fixture
def simulator() -> Iterator[PlcSimulator]:
    simulator = PlcSimulator(port=0, heartbeat_period_ms=20, auto_start_line=False)
    simulator.start()
    try:
        yield simulator
    finally:
        simulator.stop()


def test_zero_based_registers_and_sparse_write(simulator: PlcSimulator) -> None:
    client = PlcClient("localhost", simulator.port, 1, 0.2, simulated=True)
    try:
        client.connect()
        assert len(client.read_block(Reg.PLC_HEARTBEAT, REGISTER_COUNT)) == REGISTER_COUNT
        assert client.read(Reg.PLC_MODE) == 1
        client.write(Reg.PLC_TRIGGER, 1)
        client.write_many({Reg.PART_ID_LO: 0x5678, Reg.PART_ID_HI: 0x1234, Reg.RECIPE_ID: 42})
        assert client.read_part_id() == 0x12345678
        assert client.read(Reg.PLC_TRIGGER) == 1
        assert client.read(Reg.RECIPE_ID) == 42
        client.write_result(0x12345678, ResultCode.PASS, ErrorCode.IMAGE_INVALID, 70000)
        assert client.read_block(Reg.VIS_STATUS, 7) == [
            StatusBits.COMPLETE | StatusBits.READY,
            ResultCode.REVIEW,
            ErrorCode.IMAGE_INVALID,
            0x5678,
            0x1234,
            0,
            65535,
        ]
        assert simulator.stats()["parts_sent"] == 0
    finally:
        client.close()


def test_dropped_socket_is_reconnected_on_next_transaction(simulator: PlcSimulator) -> None:
    client = PlcClient("127.0.0.1", simulator.port, 1, 0.2, simulated=True)
    try:
        client.connect()
        assert client.read(Reg.PLC_MODE) == 1
        old_epoch = client.connection_epoch
        simulator.drop_connections()
        deadline = Event()
        for _ in range(30):
            try:
                client.read(Reg.PLC_MODE)
            except PLCError as exc:
                assert exc.code == ErrorCode.PLC_DISCONNECTED
                break
            deadline.wait(0.01)
        else:
            pytest.fail("The PLC did not drop the current TCP session")
        assert client.read(Reg.PLC_MODE) == 1
        assert client.connection_epoch > old_epoch
        with pytest.raises(PLCError, match="connection changed"):
            client.write_result(1, ResultCode.PASS, ErrorCode.NONE, 1, connection_epoch=old_epoch)
        assert client.read(Reg.VIS_STATUS) == StatusBits.NONE
    finally:
        client.close()


@pytest.mark.parametrize("host", ["192.0.2.55", "example.invalid"])
def test_client_refuses_non_loopback_without_flag(host: str) -> None:
    client = PlcClient(host, 502, 1, 0.1, simulated=False)
    with pytest.raises(PLCError, match="allow_real_device") as error:
        client.connect()
    assert error.value.code == ErrorCode.PLC_DISCONNECTED


def test_client_classifies_a_nonresponding_plc_as_timeout() -> None:
    release = Event()

    class NoResponse(BaseRequestHandler):
        def handle(self) -> None:
            release.wait(1)

    with TCPServer(("127.0.0.1", 0), NoResponse) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        client = PlcClient("127.0.0.1", server.server_address[1], 1, 0.05, simulated=True)
        try:
            with pytest.raises(PLCError) as error:
                client.read(Reg.PLC_MODE)
            assert error.value.code == ErrorCode.PLC_TIMEOUT
        finally:
            client.close()
            release.set()
            server.shutdown()
            worker.join(1)


def test_plc_alarms_when_vision_heartbeat_stops(simulator: PlcSimulator) -> None:
    client = PlcClient("127.0.0.1", simulator.port, 1, 0.2, simulated=True)
    try:
        client.write(Reg.VIS_HEARTBEAT, 1)
        assert client.read(Reg.PLC_ALARM) == PlcAlarm.NONE
        for _ in range(100):
            if client.read(Reg.PLC_ALARM) == PlcAlarm.VISION_HEARTBEAT_LOST:
                break
            Event().wait(0.01)
        else:
            pytest.fail("PLC did not alarm on stale vision heartbeat")
        assert simulator.stats()["alarms"] == 1
    finally:
        client.close()
