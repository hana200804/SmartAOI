"""Offscreen acceptance tests for the inspection data pages."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook
from PySide6.QtCore import QCoreApplication, QDate, QEvent, QThreadPool
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QWidget

from app.gui import i18n
from app.gui.bridge import QtBridge
from app.gui.pages.analytics import AnalyticsPage
from app.gui.pages.history import HistoryPage
from app.gui.pages.logs import LogsPage
from app.gui.pages.overview import OverviewPage
from app.gui.pages.recipes import RecipesPage
from app.gui.pages.settings import SettingsPage
from app.services.app_context import AppContext
from core.config import AppConfig, load_config, save_config
from core.errors import ErrorCode
from core.models import BBox, Defect, DefectSource, InspectionResult, Verdict
from database.repository import HistoryFilter
from vision.preprocessing.image_io import save_image

pytestmark = pytest.mark.gui

_ROOT = Path(__file__).resolve().parents[1]
_PAGES = (OverviewPage, HistoryPage, AnalyticsPage, RecipesPage, LogsPage, SettingsPage)


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def runtime(app: QApplication, tmp_path: Path) -> Iterator[tuple[AppContext, QtBridge]]:
    shutil.copytree(_ROOT / "configs" / "recipes", tmp_path / "configs" / "recipes")
    cfg = AppConfig(db_url=f"sqlite:///{tmp_path}/test.db", data_dir=tmp_path / "data")
    ctx = AppContext(root=tmp_path, config=cfg, operator="test-operator")
    bridge = QtBridge(ctx)
    i18n.set_language("en")
    try:
        yield ctx, bridge
    finally:
        assert QThreadPool.globalInstance().waitForDone(3000)
        app.processEvents()
        for widget in app.topLevelWidgets():
            if isinstance(widget, _PAGES):
                widget.close()
                widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        bridge.shutdown()


def _wait(app: QApplication, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    pytest.fail("Timed out waiting for the data page to update")


def _seed(
    ctx: AppContext,
    verdict: Verdict,
    serial: str,
    *,
    inspection_id: str | None = None,
    simulated: bool = True,
    error: ErrorCode = ErrorCode.NONE,
    image_path: Path | None = None,
    at: datetime | None = None,
) -> InspectionResult:
    now = at or datetime.now()
    context = ctx.make_context(serial_number=serial, product_code="TEST-PCB", when=now, simulated=simulated)
    recipe = ctx.recipes.load("deeppcb_demo")
    kind = "short" if verdict == Verdict.FAIL else "open"
    defects = [Defect(kind, 0.9, BBox(4, 4, 10, 10), DefectSource.GOLDEN)] if verdict != Verdict.PASS else []
    result = InspectionResult(
        inspection_id or InspectionResult.new_id(),
        context,
        recipe.name,
        recipe.version,
        verdict,
        ["Test inspection"],
        defects,
        [],
        now.timestamp(),
        120.0,
        error_code=error,
        image_path=str(image_path) if image_path else None,
    )
    ctx.repository.save_result(result, recipe=recipe)
    return result


@pytest.mark.parametrize("seeded", [False, True])
def test_data_pages_construct_and_populate(
    app: QApplication, runtime: tuple[AppContext, QtBridge], seeded: bool
) -> None:
    ctx, bridge = runtime
    if seeded:
        _seed(ctx, Verdict.FAIL, "SEED-01")
        ctx.repository.log_event("WARNING", "camera", "TIMEOUT", "Camera timeout")
        ctx.repository.audit(ctx.operator, "save", "settings", "app.yaml", {"language": "en"})
    pages = [page(ctx, bridge) for page in _PAGES]
    overview, history, analytics, recipes, logs, settings = pages
    for page in pages:
        page.resize(1150, 825)
        page.show()
        page.on_show()
    _wait(
        app, lambda: overview.rows is not None and analytics.data is not None and recipes.recipe is not None
    )
    _wait(app, lambda: not history.tasks.active("rows") and not logs.tasks.active("events"))
    assert all(page.isVisible() for page in pages)
    assert overview.table.model().rowCount() == history.table.model().rowCount() == int(seeded)
    assert analytics.data.summary.total == logs.events_table.model().rowCount() == int(seeded)
    assert recipes.recipe_list.count() == len(ctx.recipes.list()) > 0
    assert settings.shifts.rowCount() == len(ctx.config.shifts)
    if seeded:
        assert history.selected is not None and history.selected.serial_number == "SEED-01"
        assert overview.today_tiles._tiles["total"][2].text() == "1"
        assert "short" in history.metadata.toPlainText()
    else:
        for page in (overview, history, analytics, logs):
            assert page.status.text() == i18n.tr("data.empty")


def test_history_filter_trace_review_and_export(
    app: QApplication, runtime: tuple[AppContext, QtBridge], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, bridge = runtime
    image = ctx.root / "ảnh gốc.png"
    save_image(image, np.full((64, 64, 3), 83, dtype=np.uint8))
    review = _seed(ctx, Verdict.REVIEW, "A-201", image_path=image)
    _seed(ctx, Verdict.PASS, "A-201")
    _seed(ctx, Verdict.FAIL, "B-202", simulated=False)
    page = HistoryPage(ctx, bridge)
    page.show()
    page.on_show()
    _wait(app, lambda: page.count == 3)

    page.filters.serial.setText("a-201")
    _wait(app, lambda: page.count == 2)
    page.filters.verdict.setCurrentIndex(page.filters.verdict.findData(Verdict.REVIEW.value))
    _wait(app, lambda: page.count == 1 and not page.tasks.active("detail"))
    assert page.selected is not None and page.selected.inspection_id == review.inspection_id
    assert page.viewer.isVisible() and page.image_hint.text() == ""

    page.trace_button.click()
    _wait(app, lambda: not page.tasks.active("trace"))
    assert len(page.findChildren(type(page.table))) == 2
    assert page.findChildren(type(page.table))[-1].model().rowCount() == 2

    page.review_verdict.setCurrentIndex(page.review_verdict.findData(Verdict.FAIL))
    page.comment.setText("Confirmed under magnification")
    page.submit_review.click()
    _wait(app, lambda: not page.tasks.active("review") and len(page.reviews) == 1)
    assert ctx.repository.get(review.inspection_id).verdict == Verdict.REVIEW
    assert ctx.repository.reviews(review.inspection_id)[0].comment == "Confirmed under magnification"
    audit = ctx.repository.audit_entries(entity="inspection", entity_id=review.inspection_id)
    assert len(audit) == 1 and audit[0].details["final_verdict"] == "FAIL"

    target = ctx.root / "history.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), "CSV"))
    page.csv.click()
    _wait(app, lambda: target.exists() and not page.tasks.active("export"))
    contents = target.read_text(encoding="utf-8-sig")
    assert "A-201" in contents and "B-202" not in contents


def test_history_pagination_and_simulated_filter(
    app: QApplication, runtime: tuple[AppContext, QtBridge]
) -> None:
    ctx, bridge = runtime
    for index in range(101):
        _seed(ctx, Verdict.PASS, f"P-{index}", simulated=index == 100)
    page = HistoryPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: page.count == 101)
    assert page.table.model().rowCount() == 100
    page.next.click()
    _wait(app, lambda: page.page == 1 and page.table.model().rowCount() == 1)
    assert page.rows[0].serial_number == "P-0"
    page.filters.simulated.setChecked(True)
    _wait(app, lambda: page.count == 1 and page.page == 0)
    assert page.rows[0].simulated and page.rows[0].serial_number == "P-100"


def test_analytics_uses_filtered_kpi_and_exports(
    app: QApplication, runtime: tuple[AppContext, QtBridge], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, bridge = runtime
    _seed(ctx, Verdict.FAIL, "S01")
    _seed(ctx, Verdict.REVIEW, "S02")
    _seed(ctx, Verdict.PASS, "S02")
    page = AnalyticsPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: page.data is not None)
    assert page.pareto_data == ctx.kpi.pareto()
    page.filters.defect_type.setText("short")
    query = HistoryFilter(defect_type="short")
    _wait(app, lambda: page.pareto_data == ctx.kpi.pareto(query))
    assert page.data.summary.total == 1
    page.bucket.setCurrentIndex(page.bucket.findData("day"))
    _wait(app, lambda: page.data.bucket == "day")
    assert page.data.trend == ctx.kpi.trend(query, "day")
    assert int(page.data.histogram[0].sum()) == 1

    target = ctx.root / "kpi.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(target), "Excel"))
    page.export_button.click()
    _wait(app, lambda: target.exists() and not page.tasks.active("export"))
    with target.open("rb") as stream:
        book = load_workbook(stream)
        try:
            assert list(book["Pareto"].values)[1:] == ctx.kpi.pareto(query)
            assert dict(list(book["KPI"].values)[1:])["total"] == 1
        finally:
            book.close()


@pytest.mark.parametrize("recipe_name", ["deeppcb_demo", "deeppcb_golden_yolo"])
def test_recipe_validates_roi_and_archives_version(
    app: QApplication, runtime: tuple[AppContext, QtBridge], recipe_name: str
) -> None:
    ctx, bridge = runtime
    original = ctx.recipes.load(recipe_name)
    directory = ctx.root / original.golden_library
    directory.mkdir(parents=True)
    save_image(directory / "sample.png", np.full((640, 640, 3), 92, dtype=np.uint8))
    page = RecipesPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: page.recipe is not None)
    page.recipe_list.setCurrentRow(ctx.recipes.list().index(recipe_name))
    _wait(app, lambda: page.recipe is not None and page.recipe.name == recipe_name)
    assert page.roi.image_shape == (640, 640)
    page.general.inputs["description"].setText("Edited from GUI")
    page.tabs.setCurrentIndex(1)
    page.roi.draw_button.click()
    page.viewer.roi_drawn.emit(10, 20, 50, 60)
    page.roi.fields.inputs["roi_name"].setText("MARKING")
    page.roi.fields.inputs["edge_tolerance_px"].setText("11")
    page.save_button.click()
    assert "maximum" in page.roi.status.text()
    assert ctx.recipes.load(original.name).version == original.version
    page.roi.fields.inputs["edge_tolerance_px"].setText("3")
    page.save_button.click()
    _wait(app, lambda: page.recipe.version != original.version)
    saved = ctx.recipes.load(original.name)
    assert saved.description == "Edited from GUI" and saved.version == "1.0.1"
    assert saved.rules.per_source_fail_confidence == original.rules.per_source_fail_confidence
    assert saved.rois[-1].name == "MARKING" and saved.rois[-1].edge_tolerance_px == 3
    archive = ctx.recipes.recipes_dir / ".history" / original.name / f"{original.version}.yaml"
    assert archive.is_file()
    assert ctx.repository.audit_entries(entity="recipe", entity_id=original.name)[0].action == "save"
    page.tabs.setCurrentIndex(2)
    _wait(app, lambda: original.description in page.archive_view.toPlainText())


def test_settings_requires_opt_in_and_audits(
    app: QApplication, runtime: tuple[AppContext, QtBridge], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, bridge = runtime
    page = SettingsPage(ctx, bridge)
    page.plc_mode.setCurrentIndex(page.plc_mode.findData("real"))
    page.save_button.click()
    assert "allow_real_device" in page.status.text()
    assert not ctx.config_path.exists() and not ctx.repository.audit_entries()
    page.allow_real_device.setChecked(True)
    monkeypatch.setattr(page, "_confirm_real", lambda: False)
    page.save_button.click()
    assert not ctx.config_path.exists()
    monkeypatch.setattr(page, "_confirm_real", lambda: True)
    external = ctx.config.model_copy(deep=True)
    external.camera.kind = "rtsp"
    external.camera.source = "rtsp://user:secret@camera.local/stream?token=secret"
    save_config(external, ctx.config_path)
    page.camera.inputs["fps"].setText("15")
    page.general.inputs["language"].setCurrentIndex(page.general.inputs["language"].findData("vi"))
    page.general.inputs["timezone"].setText("Asia/Kolkata")
    page.general.inputs["theme"].setCurrentIndex(page.general.inputs["theme"].findData("light"))
    page.save_button.click()
    _wait(app, lambda: ctx.config_path.exists() and not page.tasks.active("save"))
    cfg = load_config(ctx.config_path)
    assert cfg.plc.mode == "real" and cfg.plc.allow_real_device
    assert ctx.config.plc.mode == "sim" and i18n.language() == "vi" and ctx.config.theme == "light"
    assert cfg.camera.source == external.camera.source and cfg.camera.fps == 15
    assert cfg.timezone == "Asia/Kolkata" and ctx.config.timezone == "Asia/Ho_Chi_Minh"
    entry = ctx.repository.audit_entries(entity="settings")[0]
    assert "secret" not in repr(entry.details)
    assert entry.actor == ctx.operator and entry.details["diff"]["plc"]["new"]["mode"] == "real"


def test_logs_filters_audit_and_tails(app: QApplication, runtime: tuple[AppContext, QtBridge]) -> None:
    ctx, bridge = runtime
    ctx.repository.log_event("WARNING", "camera", "TIMEOUT", "Camera timeout")
    ctx.repository.log_event("WARNING", "plc", "TIMEOUT", "PLC timeout")
    ctx.repository.log_event("INFO", "camera", "READY", "Camera ready")
    ctx.repository.audit(ctx.operator, "save", "settings", "app.yaml", {"language": "en"})
    log = ctx.root / "logs" / "smartaoi.log"
    log.parent.mkdir()
    log.write_text("".join(f"Dòng {i:04d}\n" for i in range(520)), encoding="utf-8")
    page = LogsPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: len(page.events) == 3)
    page.level.setCurrentIndex(page.level.findData("WARNING"))
    page.component.setText("cam")
    _wait(app, lambda: len(page.events) == 1)
    assert page.events[0].message == "Camera timeout"
    page.tabs.setCurrentIndex(1)
    _wait(app, lambda: len(page.audits) == 1)
    assert '"language": "en"' in page.audit_detail.toPlainText()
    page.tabs.setCurrentIndex(2)
    _wait(app, lambda: len(page.file_tail.toPlainText().splitlines()) == 500)
    assert page.file_tail.toPlainText().startswith("Dòng 0020")
    assert page.file_tail.toPlainText().endswith("Dòng 0519")


def test_history_does_not_pass_system_error(app: QApplication, runtime: tuple[AppContext, QtBridge]) -> None:
    ctx, bridge = runtime
    record = _seed(ctx, Verdict.REVIEW, "ERR-01", error=ErrorCode.MODEL_INFERENCE_FAILED)
    page = HistoryPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: page.selected is not None and not page.tasks.active("detail"))
    assert not page.review_verdict.model().item(1).isEnabled()
    page.review_verdict.setCurrentIndex(1)
    page.submit_review.click()
    assert not ctx.repository.reviews(record.inspection_id)
    assert "system error" in page.status.text()


def test_analytics_overnight_shift_uses_station_date(
    app: QApplication, runtime: tuple[AppContext, QtBridge]
) -> None:
    ctx, bridge = runtime
    zone = ctx.config.factory_zone
    start = datetime(2026, 1, 10, 22, tzinfo=zone)
    _seed(ctx, Verdict.PASS, "BEFORE-MIDNIGHT", at=start + timedelta(minutes=30))
    _seed(ctx, Verdict.FAIL, "AFTER-MIDNIGHT", at=start + timedelta(hours=3, minutes=30))
    _seed(ctx, Verdict.REVIEW, "MORNING", at=start + timedelta(hours=9))
    page = AnalyticsPage(ctx, bridge)
    page.bucket.setCurrentIndex(page.bucket.findData("shift"))
    page.on_show()
    _wait(app, lambda: page.data is not None)
    assert page.data.shift_codes == ["C", "A"]
    assert page.data.trend == [
        (start, 2, 1, 1, 0),
        (datetime(2026, 1, 11, 6, tzinfo=zone), 1, 0, 0, 1),
    ]

    assert page.trend.getAxis("bottom").labelText == i18n.tr(
        "analytics.shift_local", zone=ctx.config.timezone
    )


def test_analytics_short_span_has_local_axis_and_no_rate(
    app: QApplication, runtime: tuple[AppContext, QtBridge]
) -> None:
    ctx, bridge = runtime
    first = datetime(2026, 1, 1, 18, 30, tzinfo=UTC)
    _seed(ctx, Verdict.PASS, "EARLY", at=first)
    _seed(ctx, Verdict.PASS, "LATE", at=first + timedelta(seconds=9))
    page = AnalyticsPage(ctx, bridge)
    page.on_show()
    _wait(app, lambda: page.data is not None)
    tile = page.tiles._tiles["throughput"][2]
    assert tile.text() == "—"
    assert tile.toolTip() == i18n.tr("data.throughput_short")
    assert page.trend.getAxis("bottom").labelText == "Local time (Asia/Ho_Chi_Minh)"
    assert page.data.trend[0][0].strftime("%Y-%m-%d %H:%M %z") == "2026-01-02 01:00 +0700"

    page.filters.start.setDate(QDate(2026, 1, 2))
    page.filters.end.setDate(QDate(2026, 1, 2))
    page.filters.use_dates.setChecked(True)
    query = page.filters.value()
    assert query.start.astimezone(UTC) == datetime(2026, 1, 1, 17, tzinfo=UTC)
    _wait(app, lambda: page.data.summary.throughput is not None)
    assert page.data.summary.total == 2 and not tile.toolTip()


@pytest.mark.parametrize("kind, scheme", [("rtsp", "rtsp"), ("video", "https")])
def test_settings_camera_source_is_hidden_and_blank_preserves_it(
    app: QApplication,
    runtime: tuple[AppContext, QtBridge],
    kind: str,
    scheme: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx, bridge = runtime
    secrets = ("private-user", "private-password", "private-query-token")
    source = f"{scheme}://{secrets[0]}:{secrets[1]}@camera.local/stream?token={secrets[2]}"
    ctx.config.camera.kind = kind
    ctx.config.camera.source = source
    page = SettingsPage(ctx, bridge)

    def assert_hidden() -> None:
        assert page.camera_source.text() == ""
        assert page.camera_source.echoMode() == QLineEdit.EchoMode.Password
        assert page.camera_source.placeholderText() == f"{scheme}://***@camera.local/stream"
        widget_text = []
        for widget in page.findChildren(QWidget):
            for name in ("text", "displayText", "placeholderText", "toolTip", "currentText", "title"):
                getter = getattr(widget, name, None)
                if callable(getter):
                    widget_text.append(str(getter()))
        assert not any(secret in value for secret in secrets for value in widget_text)

    assert_hidden()
    page.camera.inputs["fps"].setText("20")
    page.save_button.click()
    _wait(app, lambda: not page.tasks.active("save"))
    assert_hidden()
    assert load_config(ctx.config_path).camera.source == source
    audit = ctx.repository.audit_entries(entity="settings")
    assert len(audit) == 1
    assert all(secret not in repr(audit[0].details) + caplog.text for secret in secrets)
