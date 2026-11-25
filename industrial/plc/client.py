"""Synchronous Modbus TCP transport for the vision station."""

from __future__ import annotations

import ipaddress
import logging
from collections.abc import Callable, Mapping
from threading import RLock

from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException, ModbusIOException
from pymodbus.pdu import ModbusPDU

from core.errors import ErrorCode, PLCError
from industrial.plc.register_map import Reg, ResultCode, StatusBits, join_u32, split_u32

logger = logging.getLogger(__name__)


class PlcClient:
    def __init__(
        self,
        host: str,
        port: int,
        unit_id: int,
        timeout_s: float,
        *,
        simulated: bool,
        allow_real_device: bool = False,
    ) -> None:
        if not 1 <= port <= 65535 or not 0 <= unit_id <= 255 or not timeout_s > 0:
            raise ValueError("Invalid PLC port, unit ID or timeout")
        self.host, self.port = host, port
        self.unit_id, self.timeout_s = unit_id, timeout_s
        self.simulated = simulated
        self._allow_real = allow_real_device
        # Pin localhost to the same loopback address used by the default simulator.
        self._endpoint = "127.0.0.1" if host.lower().rstrip(".") == "localhost" else host
        self._client = ModbusTcpClient(self._endpoint, port=port, timeout=timeout_s, retries=0)
        self._lock = RLock()
        self._connection_epoch = 0

    @property
    def connection_epoch(self) -> int:
        with self._lock:
            return self._connection_epoch

    def connect(self) -> None:
        with self._lock:
            if not self._allow_real:
                try:
                    ip = ipaddress.ip_address(self._endpoint)
                    loopback = ip.is_loopback or (
                        isinstance(ip, ipaddress.IPv6Address)
                        and ip.ipv4_mapped is not None
                        and ip.ipv4_mapped.is_loopback
                    )
                except ValueError:
                    loopback = False
                if not loopback:
                    raise PLCError("Connecting to a non-loopback PLC requires allow_real_device=True")
            if not self._client.connected:
                if not self._client.connect():
                    raise PLCError(f"Cannot connect to PLC at {self.host}:{self.port}")
                self._connection_epoch += 1
                logger.info("PLC connected at %s:%d (simulated=%s)", self.host, self.port, self.simulated)

    def close(self) -> None:
        with self._lock:
            self._client.close()

    def _request(self, call: Callable[..., ModbusPDU], *args: int | list[int], **kwargs: int) -> ModbusPDU:
        with self._lock:
            self.connect()
            try:
                response = call(*args, **kwargs, device_id=self.unit_id)
            except (TimeoutError, ModbusIOException) as exc:
                self.close()
                code = (
                    ErrorCode.PLC_TIMEOUT
                    if isinstance(exc, TimeoutError) or "No response received" in str(exc)
                    else ErrorCode.PLC_DISCONNECTED
                )
                raise PLCError(f"PLC transaction failed: {exc}", code) from exc
            except (ModbusException, OSError) as exc:
                self.close()
                raise PLCError(f"PLC transaction failed: {exc}", ErrorCode.PLC_DISCONNECTED) from exc
            if response.isError():
                self.close()
                raise PLCError(f"PLC rejected the transaction: {response}", ErrorCode.PLC_DISCONNECTED)
            return response

    def read(self, reg: Reg | int) -> int:
        return self.read_block(reg, 1)[0]

    def read_block(self, start: Reg | int, count: int) -> list[int]:
        if not 1 <= count <= 125 or not 0 <= start <= 65536 - count:
            raise ValueError("Invalid PLC read range")
        with self._lock:
            response = self._request(self._client.read_holding_registers, start, count=count)
            values = getattr(response, "registers", [])
            if len(values) != count:
                self.close()
                raise PLCError("PLC returned an unexpected register count")
            return values

    def write(self, reg: Reg | int, value: int) -> None:
        self._validate_word(reg, value)
        self._request(self._client.write_register, reg, value)

    def write_many(self, values: Mapping[Reg | int, int]) -> None:
        """Write contiguous runs without touching registers in the gaps."""
        entries = sorted(values.items())
        for address, value in entries:
            self._validate_word(address, value)

        with self._lock:
            while entries:
                first, value = entries[0]
                words = [value]
                for address, value in entries[1:123]:
                    if address != first + len(words):
                        break
                    words.append(value)
                self._request(self._client.write_registers, first, words)
                entries = entries[len(words) :]

    @staticmethod
    def _validate_word(address: int, value: int) -> None:
        if not isinstance(address, int) or not 0 <= address <= 65535:
            raise ValueError("PLC register address must be an unsigned 16-bit integer")
        if not isinstance(value, int) or not 0 <= value <= 65535:
            raise ValueError("PLC register value must be an unsigned 16-bit integer")

    def read_part_id(self) -> int:
        return join_u32(*self.read_block(Reg.PART_ID_LO, 2))

    def write_result(
        self,
        part_id: int,
        result: ResultCode,
        error_code: int,
        inspect_ms: int,
        *,
        connection_epoch: int | None = None,
    ) -> None:
        """Publish the result and matching part ID before asserting COMPLETE."""
        if not 0 <= part_id <= 0xFFFFFFFF or result not in (
            ResultCode.PASS,
            ResultCode.FAIL,
            ResultCode.REVIEW,
        ):
            raise ValueError("Invalid PLC result or part ID")
        if result == ResultCode.PASS and error_code != ErrorCode.NONE:
            result = ResultCode.REVIEW
        low, high = split_u32(part_id)
        with self._lock:
            if connection_epoch is not None and (
                self._connection_epoch != connection_epoch or not self._client.connected
            ):
                raise PLCError("PLC connection changed before publishing the result")
            self.write_many(
                {
                    Reg.VIS_RESULT: result,
                    Reg.VIS_ERROR_CODE: error_code,
                    Reg.ACK_PART_ID_LO: low,
                    Reg.ACK_PART_ID_HI: high,
                    Reg.VIS_INSPECT_MS: min(max(inspect_ms, 0), 65535),
                }
            )
            self.write(Reg.VIS_STATUS, StatusBits.COMPLETE | StatusBits.READY)
