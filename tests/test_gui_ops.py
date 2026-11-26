"""Offscreen acceptance tests for the operations pages."""

from __future__ import annotations

import csv
import hashlib
import time
from collections.abc import Callable, Iterator
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

from app.cli import LINES
from app.gui import i18n
from app.gui.bridge import QtBridge
from app.gui.pages import plc as plc_page
from app.gui.pages.base import BasePage
from app.gui.pages.batch import BatchPage
from app.gui.pages.camera import CameraPage
from app.gui.pages.live import LivePage
from app.gui.pages.models import ModelsPage
from app.gui.pages.plc import PlcPage
from app.gui.theme import VERDICT_HEX
from app.services.app_context import AppContext
from app.services.inspection_service import QueueFullError
from core.config import PlcConfig
from core.models import BBox, Defect, DefectSource, InspectionResult, InspectorOutput, Verdict
from industrial.plc.register_map import Reg
from tests.test_integration_line import _ctx
from tests.test_integration_line import project as project  # reuse the temporary integration project

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def runtime(app: QApplication, project: tuple, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple]:
    root, items = project
    ctx = _ctx(root)
    bridge = QtBridge(ctx, stats_interval_ms=40)
    manifest = root / "manifest.json"
    manifest.touch()
    monkeypatch.setitem(LINES, "deeppcb", ("itest", manifest))
    monkeypatch.setitem(LINES, "visa", ("itest", root / "missing.json"))
    monkeypatch.setattr("scripts.build_demo_assets.load_manifest", lambda _: items)
    i18n.set_language("vi")
    owner = QWidget()
    owner.show()

    def page(cls: type[BasePage]) -> BasePage:
        widget = cls(ctx, bridge, parent=owner)
        widget.resize(1100, 720)
        widget.show()
        return widget

    try:
        yield ctx, bridge, root, page
    finally:
        bridge.shutdown()
        owner.close()
        owner.deleteLater()
        bridge.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def wait_for(app: QApplication, condition: Callable[[], bool], timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    pytest.fail("Timed out waiting for the operations UI")


def load(app: QApplication, ctx: AppContext, bridge: QtBridge) -> None:
    bridge.load_recipe_async("itest")
    wait_for(app, lambda: ctx.recipe is not None and bridge._listener_attached)


def test_operations_pages_construct(app: QApplication, runtime: tuple) -> None:
    _, _, _, create_page = runtime
    for cls in (LivePage, BatchPage, ModelsPage, CameraPage, PlcPage):
        page = create_page(cls)
        page.on_show()
        app.processEvents()
        assert page.isVisible()
        page.close()


def test_live_renders_bridge_result(app: QApplication, runtime: tuple) -> None:
    ctx, bridge, _, create_page = runtime
    page = create_page(LivePage)
    image = np.full((64, 64, 3), 80, np.uint8)
    defect = Defect("short", 0.95, BBox(4, 4, 10, 8), DefectSource.GOLDEN)
    result = InspectionResult(
        "sample",
        ctx.make_context(part_id=11, serial_number="SN011"),
        "itest",
        "1.0.0",
        Verdict.FAIL,
        ["short found"],
        [defect],
        [InspectorOutput("golden", True, anomaly_map=image[:, :, 0] / 255)],
        time.time(),
        12.5,
    )
    bridge.result_ready.emit(result, image)
    wait_for(app, lambda: page.verdict.text() == "LỖI")
    assert VERDICT_HEX["FAIL"] in page.verdict.styleSheet()
    assert page.detail_fields["part"][1].text() == "11"
    assert page.defects.count() == 1
    assert page.heat.isEnabled()
    page.heat.setChecked(True)
    assert not np.array_equal(page.viewer._image, image)
    assert page.thumbnails[0].isVisible()
    assert not page.line.model().item(1).isEnabled()
    assert "build_demo_assets.py" in page.line.model().item(1).toolTip()
    for part_id in range(12, 30):
        bridge.result_ready.emit(
            replace(result, inspection_id=str(part_id), context=ctx.make_context(part_id=part_id)),
            image,
        )
    assert page.detail_fields["part"][1].text() == "11"
    wait_for(app, lambda: page.detail_fields["part"][1].text() == "29")
    page.thumbnails[11].click()
    assert page.detail_fields["part"][1].text() == "18"


def test_live_image_action_submits_default_fov(
    app: QApplication, runtime: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, bridge, root, create_page = runtime
    load(app, ctx, bridge)
    page = create_page(LivePage)
    image = root / "imgs/u0.png"
    renamed = image.with_name("u0_test.png")
    image.rename(renamed)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(renamed), ""))
    page.open_button.click()
    wait_for(app, lambda: page.verdict.text() == "ĐẠT")
    assert page.fov.text() == "u0"
    assert page._displayed[0].context.fov_id == "u0"


def test_line_controls_and_plc_monitor_update(
    app: QApplication, runtime: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_registers = plc_page._read_registers

    def read_between_ack_pulses(config: PlcConfig, port: int) -> list[int]:
        registers = read_registers(config, port)
        registers[Reg.PLC_RESULT_ACK] = 0
        return registers

    monkeypatch.setattr(plc_page, "_read_registers", read_between_ack_pulses)
    ctx, bridge, _, create_page = runtime
    live, plc = create_page(LivePage), create_page(PlcPage)
    live.cycle.setValue(0.10)
    live.start_button.click()
    assert not live.start_button.isEnabled() and not live.stop_button.isEnabled()
    wait_for(app, lambda: live.stop_button.isEnabled())
    wait_for(
        app, lambda: live.metrics["units"][1].text().isdigit() and int(live.metrics["units"][1].text()) >= 5
    )
    assert int(live.metrics["PASS"][1].text()) >= 4
    assert int(plc.stats_groups["simulator"][1]["parts_sent"][1].text()) >= 5
    assert plc.register_table.item(0, 2).text().isdigit()
    assert plc.timeline.rowCount() >= 4
    wait_for(app, lambda: plc._parts.get(1, (None, None, None))[1] == "plc.ack", timeout=1.0)
    assert plc.register_table.item(Reg.PLC_RESULT_ACK, 2).text() == "0"
    first_part = next(
        row for row in range(plc.timeline.rowCount()) if plc.timeline.item(row, 0).text() == "1"
    )
    assert plc.timeline.item(first_part, 2).text() == "PLC xác nhận"
    assert all(button.isEnabled() for button in plc.fault_buttons)
    live.stop_button.click()
    wait_for(app, lambda: live.start_button.isEnabled())
    assert bridge.runner is None and not any(button.isEnabled() for button in plc.fault_buttons)
    assert ctx.repository.count() >= 5


def test_batch_completes_folder_with_backpressure_and_exports(
    app: QApplication, runtime: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, bridge, root, create_page = runtime
    load(app, ctx, bridge)
    page = create_page(BatchPage)
    page.folder.setText(str(root / "imgs"))
    submit = bridge.inspect_image
    calls = 0

    def occasionally_full(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise QueueFullError("full")
        if calls == 2:
            return None
        return submit(*args)

    monkeypatch.setattr(bridge, "inspect_image", occasionally_full)
    wait_for(app, page.start_button.isEnabled)
    page.start_button.click()
    wait_for(app, lambda: page.export_button.isEnabled())
    assert page.progress.value() == page.progress.maximum() == page.table.rowCount() == 6
    assert calls == 8
    assert page.summary[Verdict.PASS].text().endswith("6")
    assert ctx.repository.count() == 6
    output = root / "batch.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), "CSV"))
    page.export_button.click()
    wait_for(app, lambda: "batch.csv" in page.status.text())
    with output.open(encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream))) == 6


def test_models_lists_hash_and_reports(app: QApplication, runtime: tuple) -> None:
    _, _, root, create_page = runtime
    folder = root / "models"
    folder.mkdir()
    data = b"local model contents"
    (folder / "sample.onnx").write_bytes(data)
    reports = root / "benchmarks" / "reports"
    reports.mkdir(parents=True)
    (reports / "sample.json").write_text('{"latency": {"p95": 9.8}, "missing": null}', encoding="utf-8")
    page = create_page(ModelsPage)
    wait_for(app, lambda: page.files_table.item(0, 0).text() == "sample.onnx")
    assert page.files_table.item(0, 3).text() == hashlib.sha256(data).hexdigest()[:12]
    assert page.reports_table.item(0, 1).text() == "latency.p95 = 9.8"


def test_camera_tests_folder_and_audits_config(app: QApplication, runtime: tuple) -> None:
    ctx, _, root, create_page = runtime
    page = create_page(CameraPage)
    page.kind.setCurrentIndex(page.kind.findData("folder"))
    page.source.setText(str(root / "imgs"))
    page.test_button.click()
    wait_for(app, lambda: page.viewer._image is not None)
    assert "grab" in page.status.text() and "ms" in page.status.text()
    page.save_button.click()
    wait_for(app, lambda: ctx.config.camera.kind == "folder")
    assert ctx.config_path.exists()
    assert ctx.repository.audit_entries()[0].action == "camera_config_saved"


def test_network_camera_editor_hides_saved_credentials(app: QApplication, runtime: tuple) -> None:
    ctx, _, _, create_page = runtime
    ctx.config.camera.kind = "rtsp"
    ctx.config.camera.source = "rtsp://user:secret@127.0.0.1/x?token=private"
    page = create_page(CameraPage)
    assert page.source.text() == ""
    assert page.source.placeholderText() == "rtsp://***@127.0.0.1/x"
    assert "secret" not in page.info.text()
    assert "private" not in page.info.text()


def test_plc_fault_buttons_are_disabled_in_real_mode(app: QApplication, runtime: tuple) -> None:
    ctx, _, _, create_page = runtime
    ctx.config.plc = PlcConfig(mode="real", allow_real_device=True)
    page = create_page(PlcPage)
    page.on_show()
    assert all(not button.isEnabled() and button.toolTip() for button in page.fault_buttons)
    assert page.params["mode"][1].text() == "Thiết bị thật"
    assert page.safety.text() == "Tín hiệu chất lượng, không phải an toàn máy"
