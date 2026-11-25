"""Modbus TCP register map shared by the PLC simulator and the vision-side client.

Topology (typical for AOI cells): the PLC is the Modbus TCP *server*, the vision
PC is the *client*. In simulation mode ``industrial/simulator`` starts a pymodbus
server on 127.0.0.1:5020 that emulates the PLC + conveyor.

All values are 16-bit holding registers (function codes 3/6/16), 0-based addresses.

Handshake for one unit (part):

    PLC                                   VISION
    ---                                   ------
    write PART_ID, set TRIGGER=1   --->   sees TRIGGER rising edge & PART_ID != last
                                          STATUS = BUSY (READY cleared)
                                          grab + inspect + decide
                                          write RESULT, ERROR_CODE, INSPECT_MS, ACK_PART_ID
                                   <---   STATUS = COMPLETE | READY
    reads RESULT (ACK_PART_ID==PART_ID)
    TRIGGER=0, RESULT_ACK=1        --->   clears COMPLETE, RESULT=NONE
    RESULT_ACK=0, next part

Timeouts: PLC raises an alarm if COMPLETE does not arrive within
``inspection_timeout_ms``; vision flags PLC_DISCONNECTED if PLC_HEARTBEAT
stops changing for ``heartbeat_timeout_ms``.

SAFETY: this interface carries *quality* signals only. Machine safety (e-stop,
light curtains, guarding) must be handled by a certified safety PLC/relay and
never depends on this software or on an AI model.
"""

from __future__ import annotations

from enum import IntEnum, IntFlag


class Reg(IntEnum):
    PLC_HEARTBEAT = 0  # PLC -> VIS, increments every heartbeat period (wraps at 65535)
    VIS_HEARTBEAT = 1  # VIS -> PLC, increments every heartbeat period
    PLC_TRIGGER = 2  # PLC -> VIS, 1 = part in position, inspect now
    PART_ID_LO = 3  # PLC -> VIS, 32-bit unit sequence id (low word)
    PART_ID_HI = 4  # PLC -> VIS, high word
    VIS_STATUS = 5  # VIS -> PLC, StatusBits
    VIS_RESULT = 6  # VIS -> PLC, ResultCode
    VIS_ERROR_CODE = 7  # VIS -> PLC, core.errors.ErrorCode
    ACK_PART_ID_LO = 8  # VIS -> PLC, echo of the part id the result belongs to
    ACK_PART_ID_HI = 9
    PLC_RESULT_ACK = 10  # PLC -> VIS, 1 = result consumed
    VIS_INSPECT_MS = 11  # VIS -> PLC, inspection time in ms (saturated at 65535)
    PLC_MODE = 12  # PLC -> VIS, 0 = AUTO, 1 = MANUAL/MAINTENANCE (vision ignores triggers)
    PLC_ALARM = 13  # PLC -> VIS, PLC-side alarm code (e.g. 1 = inspection timeout)
    RECIPE_ID = 14  # PLC -> VIS, product/recipe selector (0 = keep current)


REGISTER_COUNT = 32  # reserve space for future signals


class StatusBits(IntFlag):
    NONE = 0
    READY = 1 << 0
    BUSY = 1 << 1
    COMPLETE = 1 << 2
    ERROR = 1 << 3


class ResultCode(IntEnum):
    NONE = 0
    PASS = 1
    FAIL = 2
    REVIEW = 3


class PlcAlarm(IntEnum):
    NONE = 0
    INSPECTION_TIMEOUT = 1
    VISION_HEARTBEAT_LOST = 2


DEFAULT_SIM_HOST = "127.0.0.1"
DEFAULT_SIM_PORT = 5020  # non-privileged; real PLCs normally use 502
DEFAULT_UNIT_ID = 1


def split_u32(value: int) -> tuple[int, int]:
    value &= 0xFFFFFFFF
    return value & 0xFFFF, (value >> 16) & 0xFFFF


def join_u32(lo: int, hi: int) -> int:
    return ((hi & 0xFFFF) << 16) | (lo & 0xFFFF)
