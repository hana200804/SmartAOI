"""Read-only PLC monitoring and simulator diagnostics."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import suppress
from datetime import datetime
from typing import Any
from weakref import ref

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.gui.bridge import QtBridge
from app.gui.i18n import register, tr
from app.gui.pages.base import BasePage
from app.gui.theme import VERDICT_HEX
from app.gui.widgets.ops_common import BackgroundTask, make_table, mark_verdict, put_row, state_text
from app.services.app_context import AppContext
from core.config import PlcConfig
from core.errors import ErrorCode
from core.models import InspectionResult, Verdict
from industrial.plc.client import PlcClient
from industrial.plc.register_map import REGISTER_COUNT, PlcAlarm, Reg, ResultCode, StatusBits, join_u32
from industrial.plc.station import StationEvent

register(
    {
        "plc.connection": ("Thông số kết nối · chỉ đọc", "Connection · read only"),
        "plc.edit": ("Thay đổi thông số trong trang Cài đặt.", "Edit connection parameters in Settings."),
        "plc.mode": ("Chế độ", "Mode"),
        "plc.real": ("Thiết bị thật", "Real device"),
        "plc.host": ("Máy chủ", "Host"),
        "plc.port": ("Cổng", "Port"),
        "plc.unit": ("ID thiết bị", "Unit ID"),
        "plc.poll": ("Chu kỳ thăm dò (ms)", "Poll interval (ms)"),
        "plc.heartbeat": ("Timeout heartbeat (ms)", "Heartbeat timeout (ms)"),
        "plc.inspection": ("Timeout kiểm tra (ms)", "Inspection timeout (ms)"),
        "plc.registers": ("Thanh ghi trực tiếp", "Live registers"),
        "plc.address": ("Địa chỉ", "Address"),
        "plc.register": ("Thanh ghi", "Register"),
        "plc.value": ("Giá trị", "Value"),
        "plc.decoded": ("Diễn giải", "Decoded"),
        "plc.timeline": ("Bắt tay · 20 sản phẩm gần nhất", "Handshake · last 20 units"),
        "plc.part": ("Sản phẩm", "Part"),
        "plc.timestamp": ("Thời điểm", "Timestamp"),
        "plc.stage": ("Giai đoạn", "Stage"),
        "plc.trigger": ("Đã kích hoạt", "Triggered"),
        "plc.complete": ("Đã kiểm tra", "Inspected"),
        "plc.published": ("Đã ghi kết quả", "Result published"),
        "plc.ack": ("PLC xác nhận", "PLC acknowledged"),
        "plc.duplicate": ("Xung lặp", "Duplicate pulse"),
        "plc.offline": ("Chưa chạy dây chuyền", "Line is stopped"),
        "plc.station": ("Trạm kiểm tra", "Station"),
        "plc.simulator": ("Bộ mô phỏng", "Simulator"),
        "plc.handled": ("Đã xử lý", "Handled"),
        "plc.duplicates": ("Trùng", "Duplicates"),
        "plc.errors": ("Lỗi", "Errors"),
        "plc.last_part_id": ("ID gần nhất", "Last ID"),
        "plc.last_cycle_ms": ("Chu kỳ gần nhất (ms)", "Last cycle (ms)"),
        "plc.parts_sent": ("Đã phát", "Parts sent"),
        "plc.timeouts": ("Hết thời gian", "Timeouts"),
        "plc.alarms": ("Cảnh báo", "Alarms"),
        "plc.faults": ("Tiêm lỗi · chỉ mô phỏng", "Fault injection · simulator only"),
        "plc.fault_duplicate": ("Phát lại trigger", "Duplicate trigger"),
        "plc.fault_pause": ("Dừng heartbeat 3 s", "Pause heartbeat 3 s"),
        "plc.fault_drop": ("Ngắt kết nối", "Drop connections"),
        "plc.fault_disabled": (
            "Chỉ khả dụng khi bộ mô phỏng đang chạy.",
            "Available only while the simulator is running.",
        ),
        "plc.fault_done": ("Đã gửi yêu cầu tiêm lỗi mô phỏng.", "Simulator fault requested."),
        "plc.safety": ("Tín hiệu chất lượng, không phải an toàn máy", "Quality signals, not machine safety"),
        "plc.auto": ("Tự động", "Automatic"),
        "plc.manual": ("Thủ công / bảo trì", "Manual / maintenance"),
    }
)

STATION_KEYS = ("handled", "duplicates", "errors", "last_part_id", "last_cycle_ms")
SIMULATOR_KEYS = ("parts_sent", "pass", "fail", "review", "timeouts", "alarms")


def _read_registers(config: PlcConfig, port: int) -> list[int]:
    client = PlcClient(
        config.host,
        port,
        config.unit_id,
        timeout_s=0.35,
        simulated=config.mode == "sim",
        allow_real_device=config.allow_real_device,
    )
    try:
        return client.read_block(0, REGISTER_COUNT)
    finally:
        client.close()


class PlcPage(BasePage):
    nav_key = "nav.plc"
    _station_event = Signal(object, object)

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None) -> None:
        super().__init__(ctx, bridge, parent)
        self._snapshot: dict[str, Any] = {}
        self._registers: list[int] | None = None
        self._runner_read: object | None = None
        self._observed_runner: object | None = None
        self._parts: OrderedDict[int, tuple[float, str, Verdict | None]] = OrderedDict()
        self._register_task = BackgroundTask(self, self._registers_ready)
        self._fault_task = BackgroundTask(self, self._fault_done)
        self._fault_status: tuple[str, dict] | None = None

        root = QVBoxLayout(self)
        self.safety = QLabel()
        self.safety.setStyleSheet(f"color:{VERDICT_HEX['REVIEW']}; font-weight:700")
        root.addWidget(self.safety)
        info = QHBoxLayout()
        root.addLayout(info)
        self.connection = QGroupBox()
        info.addWidget(self.connection, 2)
        connection_layout = QVBoxLayout(self.connection)
        params = QGridLayout()
        self.params = {}
        for index, key in enumerate(("mode", "host", "port", "unit", "poll", "heartbeat", "inspection")):
            name, value = QLabel(), QLabel()
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            params.addWidget(name, index % 4, (index // 4) * 2)
            params.addWidget(value, index % 4, (index // 4) * 2 + 1)
            self.params[key] = name, value
        connection_layout.addLayout(params)
        self.edit = QLabel(wordWrap=True)
        connection_layout.addWidget(self.edit)
        self.stats_groups: dict[str, tuple[QGroupBox, dict[str, tuple[QLabel, QLabel]]]] = {}
        for title, keys in (("station", STATION_KEYS), ("simulator", SIMULATOR_KEYS)):
            group = QGroupBox()
            info.addWidget(group, 1)
            grid = QGridLayout(group)
            values = {}
            for row, key in enumerate(keys):
                label, value = QLabel(), QLabel("—")
                if key.upper() in VERDICT_HEX:
                    value.setStyleSheet(f"color:{VERDICT_HEX[key.upper()]}; font-weight:600")
                grid.addWidget(label, row, 0)
                grid.addWidget(value, row, 1)
                values[key] = label, value
            self.stats_groups[title] = group, values

        tables = QHBoxLayout()
        root.addLayout(tables, 1)
        self.register_group = QGroupBox()
        tables.addWidget(self.register_group, 5)
        regs = QVBoxLayout(self.register_group)
        self.register_status = QLabel()
        self.register_status.setTextFormat(Qt.TextFormat.PlainText)
        regs.addWidget(self.register_status)
        self.register_table = make_table(4, stretch=3)
        regs.addWidget(self.register_table)
        self.timeline_group = QGroupBox()
        tables.addWidget(self.timeline_group, 4)
        timeline = QVBoxLayout(self.timeline_group)
        self.station_state = QLabel()
        timeline.addWidget(self.station_state)
        self.timeline = make_table(4, stretch=2)
        timeline.addWidget(self.timeline)

        self.fault_group = QGroupBox()
        root.addWidget(self.fault_group)
        faults = QHBoxLayout(self.fault_group)
        self.duplicate_button, self.pause_button, self.drop_button = (
            QPushButton(),
            QPushButton(),
            QPushButton(),
        )
        self.fault_buttons = (self.duplicate_button, self.pause_button, self.drop_button)
        for button, action in zip(self.fault_buttons, ("duplicate", "pause", "drop"), strict=True):
            button.clicked.connect(lambda checked=False, key=action: self._fault(key))
            faults.addWidget(button)
        self.fault_status = QLabel(wordWrap=True)
        self.fault_status.setTextFormat(Qt.TextFormat.PlainText)
        faults.addWidget(self.fault_status, 1)

        self._station_event.connect(self._on_station_event, Qt.ConnectionType.QueuedConnection)
        bridge.stats_updated.connect(self._stats)
        bridge.line_state_changed.connect(self._line_state)
        bridge.result_ready.connect(self._result_ready)
        self.retranslate()
        self._stats(bridge.snapshot())

    def on_show(self) -> None:
        self._stats(self.bridge.snapshot())
        self._draw_timeline()

    def retranslate(self) -> None:
        self.safety.setText(tr("plc.safety"))
        self.edit.setText(tr("plc.edit"))
        for group, key in (
            (self.connection, "connection"),
            (self.register_group, "registers"),
            (self.timeline_group, "timeline"),
            (self.fault_group, "faults"),
        ):
            group.setTitle(tr(f"plc.{key}"))
        for key, (label, _) in self.params.items():
            label.setText(tr(f"plc.{key}"))
        for key, (group, values) in self.stats_groups.items():
            group.setTitle(tr(f"plc.{key}"))
            for name, (label, _) in values.items():
                label.setText(tr(f"verdict.{name.upper()}" if name.upper() in VERDICT_HEX else f"plc.{name}"))
        for button, key in zip(self.fault_buttons, ("duplicate", "pause", "drop"), strict=True):
            button.setText(tr(f"plc.fault_{key}"))
        self.register_table.setHorizontalHeaderLabels(
            [tr(f"plc.{key}") for key in ("address", "register", "value", "decoded")]
        )
        self.timeline.setHorizontalHeaderLabels(
            [tr(key) for key in ("plc.part", "plc.timestamp", "plc.stage", "ops.verdict")]
        )
        self._draw_stats()
        self._draw_registers()
        self._draw_timeline()

    def _line_state(self, state: str) -> None:
        self._stats(self.bridge.snapshot())

    def _stats(self, snapshot: dict[str, Any]) -> None:
        self._snapshot = snapshot
        runner = self.bridge.runner
        if runner is not self._observed_runner:
            self._observed_runner = runner
            self._registers = None
            self._draw_registers()
            if runner is not None:
                self._parts.clear()
                self._draw_timeline()
                if runner.station is not None:
                    owner = ref(self)

                    def receive(event: StationEvent) -> None:
                        page = owner()
                        if page is not None:
                            with suppress(RuntimeError):
                                page._station_event.emit(runner, event)

                    runner.station.on_event(receive)
        self._draw_stats()
        if self.isVisible() and runner is not None and not self._register_task.running:
            config = runner.cfg
            port = runner.simulator.port if runner.simulator is not None else config.port
            self._runner_read = runner
            self.register_status.setText(tr("ops.working") if self._registers is None else "")
            self._register_task.start(lambda: _read_registers(config, port))
        elif runner is None:
            self.register_status.setText(tr("plc.offline"))

    def _draw_stats(self) -> None:
        runner = self.bridge.runner
        cfg = runner.cfg if runner is not None else self.ctx.config.plc
        port = runner.simulator.port if runner is not None and runner.simulator is not None else cfg.port
        for key, value in {
            "mode": tr("app.simulated" if cfg.mode == "sim" else "plc.real"),
            "host": cfg.host,
            "port": port,
            "unit": cfg.unit_id,
            "poll": cfg.poll_ms,
            "heartbeat": cfg.heartbeat_timeout_ms,
            "inspection": cfg.inspection_timeout_ms,
        }.items():
            self.params[key][1].setText(str(value))
        line = self._snapshot.get("line") or {}
        self.station_state.setText(state_text(line.get("station_state")) if line else tr("plc.offline"))
        for group, values in (("station", line.get("station") or {}), ("simulator", line.get("plc") or {})):
            for key, (_, label) in self.stats_groups[group][1].items():
                value = values.get(key)
                label.setText(
                    "—" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)
                )
        available = cfg.mode == self.ctx.config.plc.mode == "sim" and self.bridge.simulator is not None
        for button in self.fault_buttons:
            button.setEnabled(available and not self._fault_task.running)
            button.setToolTip("" if available else tr("plc.fault_disabled"))
        self.fault_status.setText(
            tr("plc.fault_disabled")
            if not available
            else tr(self._fault_status[0], **self._fault_status[1])
            if self._fault_status
            else ""
        )

    @staticmethod
    def _decoded(reg: Reg, value: int) -> str:
        if reg == Reg.VIS_STATUS:
            return " | ".join(bit.name for bit in StatusBits if value & bit) or StatusBits.NONE.name
        if reg == Reg.PLC_MODE:
            return tr("plc.auto" if value == 0 else "plc.manual")
        enum = {Reg.VIS_RESULT: ResultCode, Reg.PLC_ALARM: PlcAlarm}.get(reg)
        if enum is not None and value in enum:
            name = enum(value).name
            return tr(f"verdict.{name}") if name in VERDICT_HEX else name
        return ""

    def _draw_registers(self) -> None:
        self.register_table.setRowCount(len(Reg))
        for row, reg in enumerate(Reg):
            value = self._registers[reg] if self._registers is not None else None
            put_row(
                self.register_table,
                row,
                (int(reg), reg.name, value, self._decoded(reg, value) if value is not None else ""),
            )
            if reg == Reg.VIS_RESULT and value in (1, 2, 3):
                mark_verdict(self.register_table.item(row, 3), Verdict(ResultCode(value).name))

    def _registers_ready(self, registers: list[int] | None, error: Exception | None) -> None:
        if self.bridge.runner is not self._runner_read:
            return
        self._registers = registers
        self.register_status.setText(tr("ops.error", detail=str(error)) if error else "")
        self._draw_registers()
        if registers is not None and registers[Reg.PLC_RESULT_ACK] and self._parts:
            part_id = join_u32(registers[Reg.PART_ID_LO], registers[Reg.PART_ID_HI])
            if part_id in self._parts:
                timestamp, _, verdict = self._parts[part_id]
                self._parts[part_id] = timestamp, "plc.ack", verdict
                self._draw_timeline()

    @Slot(object, object)
    def _on_station_event(self, runner: object, event: StationEvent) -> None:
        if self.bridge.runner is not runner or event["part_id"] is None:
            return
        part = event["part_id"]
        stage = {"BUSY": "plc.trigger", "READY": "plc.published"}.get(event["state"])
        if event["code"] == ErrorCode.DUPLICATE_TRIGGER:
            stage = "plc.duplicate"
        if stage is not None:
            self._record_part(part, event["timestamp"], stage)

    @Slot(object, object)
    def _result_ready(self, result: InspectionResult, image: object) -> None:
        if self.bridge.runner is not None and result.context.part_id is not None:
            self._record_part(result.context.part_id, result.started_at, "plc.complete", result.verdict)

    def _record_part(self, part: int, timestamp: float, stage: str, verdict: Verdict | None = None) -> None:
        if part in self._parts:
            timestamp, previous, old_verdict = self._parts[part]
            verdict = verdict if verdict is not None else old_verdict
            if previous in {"plc.published", "plc.ack"} and stage == "plc.complete":
                stage = previous
        self._parts[part] = timestamp, stage, verdict
        self._parts.move_to_end(part)
        if len(self._parts) > 20:
            self._parts.popitem(last=False)
        if self.isVisible():
            self._draw_timeline()

    def _draw_timeline(self) -> None:
        if not self._parts:
            self.timeline.setRowCount(1)
            put_row(self.timeline, 0, (None, None, tr("ops.empty"), None))
            return
        self.timeline.setRowCount(len(self._parts))
        for row, (part, (timestamp, stage, verdict)) in enumerate(reversed(self._parts.items())):
            put_row(
                self.timeline,
                row,
                (part, datetime.fromtimestamp(timestamp).strftime("%H:%M:%S.%f")[:-3], tr(stage), None),
            )
            if verdict is not None:
                mark_verdict(self.timeline.item(row, 3), verdict)

    def _fault(self, key: str) -> None:
        simulator = self.bridge.simulator
        if self.ctx.config.plc.mode != "sim" or simulator is None:
            return
        action = {
            "duplicate": simulator.inject_duplicate_trigger,
            "pause": lambda: simulator.pause_heartbeat(3),
            "drop": simulator.drop_connections,
        }[key]
        if self._fault_task.start(action):
            self._fault_status = "ops.working", {}
            self._draw_stats()

    def _fault_done(self, value: object, error: Exception | None) -> None:
        self._fault_status = ("ops.error", {"detail": str(error)}) if error else ("plc.fault_done", {})
        self._draw_stats()
