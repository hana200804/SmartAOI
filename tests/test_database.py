"""Exercise SQLite storage, reporting, exports, and image retention."""

import csv
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook
from sqlalchemy import MetaData, create_engine, text
from sqlalchemy.orm import sessionmaker

from core.config import AppConfig, shift_for
from core.errors import DatabaseError
from core.models import (
    BBox,
    Defect,
    DefectSource,
    InspectionContext,
    InspectionResult,
    InspectorOutput,
    Verdict,
)
from core.recipe import DecisionRules, Recipe, TypeRule
from core.recipe_manager import RecipeManager
from database import session as db_session
from database.export import export_csv, export_excel
from database.image_store import ImageStore
from database.kpi import KpiCalculator
from database.models import Base
from database.repository import HistoryFilter, InspectionRepository
from database.session import Database, create_db

_BASE = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[InspectionRepository]:
    db = create_db(f"sqlite:///{tmp_path / 'dữ liệu' / 'test.db'}")
    try:
        yield InspectionRepository(db)
    finally:
        db.close()


def _defect(kind: str, confidence: float = 0.85, source: DefectSource = DefectSource.GOLDEN) -> Defect:
    return Defect(kind, confidence, BBox(1, 2, 3, 4), source, "BOARD", 8, {"source": "ảnh mẫu"})


def _result(
    serial: str | None = None,
    verdict: Verdict = Verdict.PASS,
    *,
    started_at: datetime = _BASE,
    total_ms: float = 10.0,
    product: str = "PCB",
    line: str = "LINE-SIM-01",
    simulated: bool = True,
    defects: list[Defect] | None = None,
) -> InspectionResult:
    return InspectionResult(
        inspection_id=InspectionResult.new_id(),
        context=InspectionContext(
            product,
            serial,
            line_name=line,
            shift_code=shift_for(started_at),
            part_id=4_294_967_295,
            simulated=simulated,
        ),
        recipe_name="board",
        recipe_version="1.0.0",
        verdict=verdict,
        reasons=["TEST: fixture"],
        defects=defects or [],
        outputs=[InspectorOutput("golden", True, model_version="test", elapsed_ms=3)],
        started_at=started_at.timestamp(),
        total_ms=total_ms,
        anomaly_score=0.1,
        image_path="dữ liệu/images/raw.png",
        result_image_path="dữ liệu/images/result.png",
    )


def test_save_get_roundtrip_and_recipe_config(repo: InspectionRepository) -> None:
    recipe = Recipe(
        name="board",
        rules=DecisionRules(fail_confidence=0.80, per_type={"open": TypeRule(min_confidence=0.90)}),
    )
    result = _result("S-01", Verdict.REVIEW, defects=[_defect("open"), _defect("short", confidence=0.82)])
    row_id = InspectionRepository(repo.db, recipe=recipe).save_result(result)
    row = repo.get(result.inspection_id)
    assert row is not None and row.id == row_id
    assert row.verdict == result.verdict
    assert row.reasons == result.reasons
    assert row.defects == result.defects
    assert row.serial_number == "S-01" and row.part_id == 4_294_967_295
    assert row.simulated is True and row.started_at == _BASE and row.started_at.tzinfo is UTC
    assert row.config_hash == RecipeManager.config_hash(recipe)
    assert row.defect_count == 2 and row.confirmed_defect_count == 1
    assert row.max_confidence == result.max_confidence() and row.anomaly_score == result.anomaly_score
    assert row.inspector_timings == {"golden": 3} and row.model_versions == {"golden": "test"}
    assert row.image_path == result.image_path and row.result_image_path == result.result_image_path
    assert repo.get("missing") is None


def test_confirmed_count_respects_defect_source(repo: InspectionRepository) -> None:
    recipe = Recipe(
        name="board", rules=DecisionRules(per_source_fail_confidence={DefectSource.DETECTOR: 0.80})
    )
    result = _result(
        verdict=Verdict.FAIL,
        defects=[
            _defect("short", 0.60),
            _defect("short", 0.60, DefectSource.DETECTOR),
            _defect("open", 0.7999, DefectSource.DETECTOR),
            _defect("pin_hole", 0.80, DefectSource.DETECTOR),
        ],
    )
    repo.save_result(result, recipe=recipe)
    row = repo.get(result.inspection_id)
    assert row is not None
    assert row.defect_count == 4
    assert row.confirmed_defect_count == 2


@pytest.mark.parametrize("verdict", [Verdict.REVIEW, Verdict.FAIL])
def test_save_result_with_nonfinite_measurements(repo: InspectionRepository, verdict: Verdict) -> None:
    result = _result("S-01", verdict, total_ms=float("-inf"), defects=[_defect("open", float("nan"))])
    result.anomaly_score = float("inf")
    result.outputs[0].elapsed_ms = float("nan")
    result.reasons = ["INVALID_SCORE: anomaly anomaly_score=inf"]

    repo.save_result(result)

    row = repo.get(result.inspection_id)
    assert row is not None and row.verdict == verdict
    assert row.reasons[:1] == result.reasons
    assert any("total_ms=-inf" in reason for reason in row.reasons)
    assert any("max_confidence=nan" in reason for reason in row.reasons)
    assert any("golden" in reason and "elapsed_ms=nan" in reason for reason in row.reasons)
    assert row.anomaly_score is None and row.max_confidence is None and row.total_ms is None
    assert row.inspector_timings == {"golden": None}
    assert row.defect_count == 1 and row.confirmed_defect_count == 0
    assert row.defects[0].confidence is None
    assert row.defects[0].extra == {"source": "ảnh mẫu", "invalid_confidence": "nan"}
    assert row.defects[0].to_dict()["confidence"] is None
    assert "invalid_confidence" not in result.defects[0].extra
    with repo.db.engine.connect() as connection:
        assert connection.exec_driver_sql(
            "SELECT total_ms, anomaly_score, max_confidence, json_type(inspector_timings, '$.golden') FROM inspections"
        ).one() == (None, None, None, "null")
        assert connection.exec_driver_sql("SELECT confidence FROM defects").one() == (None,)
    calc = KpiCalculator(repo.db)
    summary = calc.summary()
    assert summary.total == 1 and (summary.mean_total_ms, summary.p95_total_ms) == (0.0, 0.0)
    repo.save_result(_result(total_ms=13))
    summary = calc.summary()
    assert summary.total == 2 and (summary.mean_total_ms, summary.p95_total_ms) == (13.0, 13.0)


@pytest.mark.parametrize("legacy_sqlite", [True, False])
def test_upgrade_v1_database_preserves_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_sqlite: bool
) -> None:
    if legacy_sqlite:
        monkeypatch.setattr(db_session, "sqlite_version_info", (3, 45, 0), raising=False)
    url = f"sqlite:///{tmp_path / 'v1.db'}"
    metadata = MetaData()
    for table in Base.metadata.sorted_tables:
        table.to_metadata(metadata)
    metadata.tables["inspections"].c.total_ms.nullable = False
    metadata.tables["defects"].c.confidence.nullable = False
    engine = create_engine(url)
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(metadata.tables["schema_version"].insert().values(id=1, version=1))
        connection.exec_driver_sql("CREATE INDEX ix_custom_station ON inspections (station_name)")
        connection.exec_driver_sql("CREATE VIEW timed_inspections AS SELECT id, total_ms FROM inspections")

    old_db = Database(engine, sessionmaker(engine))
    old_repo = InspectionRepository(old_db)
    previous = _result("old-serial", Verdict.REVIEW, defects=[_defect("open")])
    previous_id = old_repo.save_result(previous)
    review_id = old_repo.add_review(previous.inspection_id, "Hà", Verdict.PASS)
    old_db.close()

    upgraded = create_db(url)
    try:
        repo = InspectionRepository(upgraded)
        row = repo.get(previous.inspection_id)
        assert row is not None and row.id == previous_id and row.defects == previous.defects
        assert repo.reviews(previous.inspection_id)[0].id == review_id
        result = _result(
            "new-serial", Verdict.REVIEW, total_ms=float("inf"), defects=[_defect("open", float("inf"))]
        )
        repo.save_result(result)
        row = repo.get(result.inspection_id)
        assert row is not None and row.total_ms is None and row.defects[0].confidence is None
        with upgraded.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert not connection.exec_driver_sql("PRAGMA foreign_key_check").all()
            assert connection.exec_driver_sql("SELECT count(*) FROM timed_inspections").scalar_one() == 2
            assert (
                connection.exec_driver_sql(
                    "SELECT count(*) FROM sqlite_schema WHERE name = 'ix_custom_station'"
                ).scalar_one()
                == 1
            )
            assert connection.exec_driver_sql("SELECT version FROM schema_version").scalar_one() == 2
    finally:
        upgraded.close()


def test_history_filters_pagination_and_traceability(repo: InspectionRepository) -> None:
    earlier = _result(
        "AB%_123", Verdict.FAIL, started_at=_BASE + timedelta(hours=6), defects=[_defect("open")]
    )
    later = _result("AB%_123", Verdict.PASS, started_at=_BASE + timedelta(hours=7))
    other = _result(
        "ABxy123",
        Verdict.FAIL,
        started_at=_BASE + timedelta(hours=15),
        product="Other",
        line="L2",
        simulated=False,
        defects=[_defect("short")],
    )
    for result in (later, earlier, other):
        repo.save_result(result)
    filters = {
        HistoryFilter(start=_BASE + timedelta(hours=6), end=_BASE + timedelta(hours=7)): [earlier],
        HistoryFilter(shift_code="A"): [later, earlier],
        HistoryFilter(product_code="Other"): [other],
        HistoryFilter(line_name="L2"): [other],
        HistoryFilter(verdict=Verdict.FAIL): [other, earlier],
        HistoryFilter(defect_type="open"): [earlier],
        HistoryFilter(serial_contains="%_"): [later, earlier],
        HistoryFilter(simulated=False): [other],
    }
    for criteria, expected in filters.items():
        assert repo.count(criteria) == len(expected)
        assert [row.inspection_id for row in repo.query(criteria)] == [
            result.inspection_id for result in expected
        ]
    assert [row.inspection_id for row in repo.query(limit=1, offset=1)] == [later.inspection_id]
    assert [row.inspection_id for row in repo.by_serial("AB%_123")] == [
        earlier.inspection_id,
        later.inspection_id,
    ]


def test_review_event_and_recipe_audit(repo: InspectionRepository, tmp_path: Path) -> None:
    result = _result(verdict=Verdict.REVIEW)
    repo.save_result(result)
    review = repo.add_review(result.inspection_id, "Hà", Verdict.FAIL, "Xác nhận lỗi")
    row = repo.get(result.inspection_id)
    assert row is not None and row.verdict == Verdict.REVIEW
    assert repo.reviews(result.inspection_id)[0].id == review
    assert repo.reviews(result.inspection_id)[0].final_verdict == Verdict.FAIL
    with pytest.raises(ValueError, match="PASS or FAIL"):
        repo.add_review(result.inspection_id, "Hà", Verdict.REVIEW)
    assert repo.audit_entries(entity="inspection", entity_id=result.inspection_id)[0].details == {
        "review_id": review,
        "final_verdict": "FAIL",
        "comment": "Xác nhận lỗi",
    }
    repo.log_event("info", "plc", "SIM", "Simulated PLC connected")
    event = repo.log_event("error", "camera", 11, "Simulated camera timeout")
    assert [row.id for row in repo.events(level="ERROR")] == [event]
    assert repo.events(limit=1)[0].code == "11"

    def audit(actor: str, action: str, details: dict) -> None:
        repo.audit(actor, action, "recipe", details["name"], details)

    manager = RecipeManager(tmp_path / "recipes", audit)
    manager.save(Recipe(name="board"), "Hà")
    assert repo.audit_entries(entity="recipe", actor="Hà")[0].details["new_version"] == "1.0.0"


def test_kpi_pareto_and_trend(repo: InspectionRepository) -> None:
    rows = [
        _result(
            "S1",
            Verdict.FAIL,
            started_at=_BASE + timedelta(hours=5, minutes=45),
            defects=[_defect("open"), _defect("short")],
        ),
        _result("S1", started_at=_BASE + timedelta(hours=6), total_ms=20),
        _result(
            "S2",
            started_at=_BASE + timedelta(hours=6, minutes=1),
            total_ms=30,
            defects=[_defect("open", 0.30)],
        ),
        _result(
            "S3",
            Verdict.REVIEW,
            started_at=_BASE + timedelta(hours=14),
            total_ms=40,
            defects=[_defect("system", source=DefectSource.SYSTEM)],
        ),
        _result(
            verdict=Verdict.FAIL,
            started_at=_BASE + timedelta(hours=22),
            total_ms=50,
            defects=[_defect("scratch")],
        ),
    ]
    for result in rows:
        repo.save_result(result)
    calc = KpiCalculator(repo.db, config=AppConfig(timezone="UTC"))
    filters = HistoryFilter(start=_BASE + timedelta(hours=5), end=_BASE + timedelta(hours=23))
    summary = calc.summary(filters)
    assert (summary.total, summary.pass_count, summary.fail_count, summary.review_count) == (5, 2, 2, 1)
    assert (summary.pass_rate, summary.defect_rate, summary.review_rate) == (0.40, 0.40, 0.20)
    assert (summary.mean_total_ms, summary.p95_total_ms, summary.throughput, summary.fpy) == (
        30,
        48,
        5 / 18,
        1 / 3,
    )
    assert calc.summary(HistoryFilter(verdict=Verdict.PASS)).fpy == 0.5
    assert calc.summary(HistoryFilter(defect_type="scratch")).fpy is None
    assert calc.summary(HistoryFilter(line_name="missing")).total == 0
    assert calc.pareto(filters) == [
        ("open", 2, 40.0),
        ("scratch", 1, 60.0),
        ("short", 1, 80.0),
        ("system", 1, 100.0),
    ]
    assert calc.pareto(HistoryFilter(defect_type="open")) == [("open", 2, 100.0)]
    assert calc.trend(filters, "hour") == [
        (_BASE + timedelta(hours=5), 1, 0, 1, 0),
        (_BASE + timedelta(hours=6), 2, 2, 0, 0),
        (_BASE + timedelta(hours=14), 1, 0, 0, 1),
        (_BASE + timedelta(hours=22), 1, 0, 1, 0),
    ]
    assert calc.trend(filters, "day") == [(_BASE, 5, 2, 2, 1)]
    assert calc.trend(filters, "shift") == [
        (_BASE - timedelta(hours=2), 1, 0, 1, 0),
        (_BASE + timedelta(hours=6), 2, 2, 0, 0),
        (_BASE + timedelta(hours=14), 1, 0, 0, 1),
        (_BASE + timedelta(hours=22), 1, 0, 1, 0),
    ]
    next_day = _result(
        "S4", started_at=_BASE + timedelta(days=1, hours=5, minutes=59, seconds=59, microseconds=999999)
    )
    repo.save_result(next_day)
    assert calc.trend(bucket="shift")[-1] == (_BASE + timedelta(hours=22), 2, 1, 1, 0)


def test_fpy_first_inspection_respects_simulation_filter(repo: InspectionRepository) -> None:
    repo.save_result(_result("S01", Verdict.FAIL))
    repo.save_result(_result("S01", simulated=False, started_at=_BASE + timedelta(hours=1)))
    calc = KpiCalculator(repo.db)
    assert calc.summary().fpy == 0
    assert calc.summary(HistoryFilter(simulated=False)).fpy == 1


def test_export_csv_excel(repo: InspectionRepository, tmp_path: Path) -> None:
    repo.save_result(_result("=1+2", defects=[_defect("open")]))
    rows = repo.query()
    calc = KpiCalculator(repo.db)
    csv_path = tmp_path / "xuất" / "lịch sử.csv"
    excel_path = tmp_path / "xuất" / "lịch sử.xlsx"
    export_csv(rows, csv_path)
    export_excel(rows, calc.summary(), calc.pareto(), excel_path)
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        record = next(csv.DictReader(stream))
    assert record["serial_number"] == "'=1+2"
    assert record["inspection_id"] == rows[0].inspection_id
    workbook = load_workbook(excel_path)
    try:
        assert workbook.sheetnames == ["History", "KPI", "Pareto"]
        history = workbook["History"]
        values = dict(zip((cell.value for cell in history[1]), history[2], strict=True))
        assert values["serial_number"].data_type == "s" and values["serial_number"].value == "=1+2"
        assert values["started_at"].value == _BASE.isoformat()
        assert all(sheet.freeze_panes == "A2" for sheet in workbook)
        assert dict(workbook["KPI"].values)["total"] == 1
        assert tuple(workbook["Pareto"].values)[1] == ("open", 1, 100)
    finally:
        workbook.close()


def test_write_error_rolls_back_inspection(repo: InspectionRepository) -> None:
    with repo.db.engine.begin() as connection:
        connection.execute(text("DROP TABLE defects"))
    with pytest.raises(DatabaseError, match="no such table: defects"):
        repo.save_result(_result(defects=[_defect("open")]))
    assert repo.count() == 0


def test_restart_persistence_and_sqlite_pragmas(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'persist.db'}"
    db = create_db(url)
    result = _result("S1", defects=[_defect("open")])
    InspectionRepository(db).save_result(result)
    db.close()
    new_db = create_db(url)
    try:
        record = InspectionRepository(new_db).get(result.inspection_id)
        assert record is not None and record.defects == result.defects
        with new_db.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert connection.exec_driver_sql("PRAGMA journal_mode").scalar_one() == "wal"
            assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one() > 0
            assert connection.exec_driver_sql("SELECT count(*) FROM schema_version").scalar_one() == 1
        with new_db.engine.begin() as connection:
            connection.exec_driver_sql("DELETE FROM inspections")
            assert connection.exec_driver_sql("SELECT count(*) FROM defects").scalar_one() == 0
    finally:
        new_db.close()


def test_concurrent_writes(repo: InspectionRepository) -> None:
    barrier = Barrier(2, timeout=3)

    def write(prefix: str) -> None:
        barrier.wait()
        for index in range(50):
            repo.save_result(_result(f"{prefix}-{index}", defects=[_defect("short")]))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, ["first", "second"]))
    assert repo.count() == 100
    assert repo.count(HistoryFilter(defect_type="short")) == 100


def test_image_store_unicode_and_retention(tmp_path: Path, synthetic_board: np.ndarray) -> None:
    store = ImageStore(tmp_path / "dữ liệu")
    now = datetime.now(UTC)
    raw, result = store.save("today", synthetic_board, synthetic_board, now)
    assert raw is not None and result is not None
    assert Path(raw).is_file() and Path(result).is_file()
    restored = cv2.imdecode(np.fromfile(raw, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(restored, synthetic_board)
    older, unused = store.save("older", synthetic_board, None, now - timedelta(days=5))
    assert older is not None and unused is None
    notes = Path(older).with_name("notes.txt")
    notes.write_text("Giữ lại", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid inspection ID"):
        store.save("../bad", synthetic_board, None, now)
    with pytest.raises(OSError, match="encode inspection image"):
        store.save("broken", synthetic_board, np.empty((0, 0), np.uint8), now)
    assert not (Path(raw).parents[1] / "broken").exists()
    assert store.purge_older_than(2) == 1
    assert not Path(older).exists() and Path(raw).exists()
    assert notes.is_file()


def test_throughput_requires_ten_minutes(repo: InspectionRepository) -> None:
    repo.save_result(_result("EARLY"))
    repo.save_result(_result("RECENT", started_at=_BASE + timedelta(seconds=9)))
    calc = KpiCalculator(repo.db)
    assert calc.summary().throughput is None
    short = HistoryFilter(start=_BASE, end=_BASE + timedelta(minutes=10, microseconds=-1))
    assert calc.summary(short).throughput is None
    threshold = HistoryFilter(start=_BASE, end=_BASE + timedelta(minutes=10))
    assert calc.summary(threshold).throughput == 12
    repo.save_result(_result("LATE", started_at=_BASE + timedelta(minutes=10)))
    assert calc.summary().throughput == 18
    assert calc.summary(HistoryFilter(line_name="missing")).throughput is None


def test_trends_bucket_factory_hours_days_and_overnight_shifts(repo: InspectionRepository) -> None:
    config = AppConfig()
    zone = config.factory_zone
    previous_night = datetime(2026, 1, 10, 22, tzinfo=zone)
    midnight = datetime(2026, 1, 11, tzinfo=zone)
    morning = datetime(2026, 1, 11, 6, tzinfo=zone)
    late_hour = midnight + timedelta(hours=1)
    repo.save_result(_result("NIGHT-PASS", started_at=previous_night + timedelta(minutes=30)))
    repo.save_result(_result("NIGHT-FAIL", Verdict.FAIL, started_at=late_hour + timedelta(minutes=30)))
    repo.save_result(_result("MORNING", Verdict.REVIEW, started_at=morning))
    assert repo.query()[0].started_at == morning.astimezone(UTC)

    calc = KpiCalculator(repo.db, config=config)
    assert calc.trend(bucket="hour") == [
        (previous_night, 1, 1, 0, 0),
        (late_hour, 1, 0, 1, 0),
        (morning, 1, 0, 0, 1),
    ]
    assert calc.trend(bucket="day") == [
        (datetime(2026, 1, 10, tzinfo=zone), 1, 1, 0, 0),
        (midnight, 2, 0, 1, 1),
    ]
    assert calc.trend(bucket="shift") == [
        (previous_night, 2, 1, 1, 0),
        (morning, 1, 0, 0, 1),
    ]


def test_trend_keeps_two_local_hours_when_clocks_turn_back(repo: InspectionRepository) -> None:
    config = AppConfig(timezone="America/New_York")
    repo.save_result(_result("FIRST", started_at=datetime(2026, 11, 1, 5, 32, tzinfo=UTC)))
    repo.save_result(_result("SECOND", Verdict.FAIL, started_at=datetime(2026, 11, 1, 6, 23, tzinfo=UTC)))
    trend = KpiCalculator(repo.db, config=config).trend()
    assert [start.strftime("%H:%M %z") for start, *_ in trend] == ["01:00 -0400", "01:00 -0500"]
    assert [entry[1:] for entry in trend] == [(1, 1, 0, 0), (1, 0, 1, 0)]
