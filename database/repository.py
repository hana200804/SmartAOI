"""Session-independent inspection history, reviews, and activity logs."""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from math import isfinite
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from sqlalchemy.sql.elements import ColumnElement

from core.decision_engine import defect_fail_threshold, defect_threshold
from core.errors import DatabaseError
from core.models import BBox, Defect, DefectSource, InspectionResult, Verdict
from core.recipe import DecisionRules, Recipe
from core.recipe_manager import config_hash
from database.models import AuditEntry, DefectRecord, Inspection, OperatorReview, SystemEvent
from database.session import Database, as_utc


@dataclass(frozen=True)
class HistoryFilter:
    start: datetime | None = None
    end: datetime | None = None
    shift_code: str | None = None
    product_code: str | None = None
    line_name: str | None = None
    verdict: Verdict | None = None
    defect_type: str | None = None
    serial_contains: str | None = None
    simulated: bool | None = None


ALL_HISTORY = HistoryFilter()


@dataclass(frozen=True)
class UnscoredDefect:
    """A historical defect whose confidence could not be stored as a number."""

    defect_type: str
    bbox: BBox
    source: DefectSource
    roi_name: str | None
    area_px: int
    extra: dict[str, Any]
    confidence: None = field(init=False, default=None)

    @property
    def effective_area(self) -> int:
        return self.area_px

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "source": self.source.value}


@dataclass(frozen=True)
class InspectionRow:
    id: int
    inspection_id: str
    product_code: str
    serial_number: str | None
    part_id: int | None
    line_name: str
    station_name: str
    shift_code: str
    operator: str
    started_at: datetime
    total_ms: float | None
    verdict: Verdict
    error_code: int
    reasons: list[str]
    recipe_name: str
    recipe_version: str
    config_hash: str | None
    model_versions: dict[str, str]
    anomaly_score: float | None
    max_confidence: float | None
    defect_count: int
    confirmed_defect_count: int
    image_path: str | None
    result_image_path: str | None
    simulated: bool
    inspector_timings: dict[str, float | None]
    defects: list[Defect | UnscoredDefect]


@dataclass(frozen=True)
class ReviewRow:
    id: int
    inspection_id: str
    ts: datetime
    operator: str
    final_verdict: Verdict
    comment: str


@dataclass(frozen=True)
class EventRow:
    id: int
    ts: datetime
    level: str
    component: str
    code: str
    message: str


@dataclass(frozen=True)
class AuditRow:
    id: int
    ts: datetime
    actor: str
    action: str
    entity: str
    entity_id: str
    details: dict[str, Any]


def history_conditions(filters: HistoryFilter) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = []
    if filters.start is not None:
        conditions.append(Inspection.started_at >= as_utc(filters.start))
    if filters.end is not None:
        conditions.append(Inspection.started_at < as_utc(filters.end))
    for column, value in (
        (Inspection.shift_code, filters.shift_code),
        (Inspection.product_code, filters.product_code),
        (Inspection.line_name, filters.line_name),
        (Inspection.verdict, filters.verdict),
        (Inspection.simulated, filters.simulated),
    ):
        if value is not None:
            conditions.append(column == value)
    if filters.defect_type is not None:
        conditions.append(Inspection.defects.any(DefectRecord.defect_type == filters.defect_type))
    if filters.serial_contains:
        conditions.append(Inspection.serial_number.icontains(filters.serial_contains, autoescape=True))
    return conditions


def _defect_row(defect: DefectRecord) -> Defect | UnscoredDefect:
    fields = {
        "defect_type": defect.defect_type,
        "bbox": BBox(defect.x, defect.y, defect.w, defect.h),
        "source": defect.source,
        "roi_name": defect.roi_name,
        "area_px": defect.area_px,
        "extra": defect.extra,
    }
    if defect.confidence is None:
        return UnscoredDefect(**fields)
    return Defect(confidence=defect.confidence, **fields)


def _inspection_row(row: Inspection) -> InspectionRow:
    return InspectionRow(
        id=row.id,
        inspection_id=row.inspection_id,
        product_code=row.product_code,
        serial_number=row.serial_number,
        part_id=row.part_id,
        line_name=row.line_name,
        station_name=row.station_name,
        shift_code=row.shift_code,
        operator=row.operator,
        started_at=as_utc(row.started_at),
        total_ms=row.total_ms,
        verdict=row.verdict,
        error_code=row.error_code,
        reasons=row.reasons,
        recipe_name=row.recipe_name,
        recipe_version=row.recipe_version,
        config_hash=row.config_hash,
        model_versions=row.model_versions,
        anomaly_score=row.anomaly_score,
        max_confidence=row.max_confidence,
        defect_count=row.defect_count,
        confirmed_defect_count=row.confirmed_defect_count,
        image_path=row.image_path,
        result_image_path=row.result_image_path,
        simulated=row.simulated,
        inspector_timings=row.inspector_timings,
        defects=[_defect_row(defect) for defect in row.defects],
    )


def _measurement(value: float | None, name: str, reasons: list[str]) -> float | None:
    if value is None:
        return None
    number = float(value)
    if isfinite(number):
        return number
    reasons.append(f"INVALID_MEASUREMENT: {name}={number!r}")
    return None


class InspectionRepository:
    def __init__(self, db: Database, *, recipe: Recipe | None = None) -> None:
        self.db = db
        self._recipe = recipe

    def save_result(self, result: InspectionResult, *, recipe: Recipe | None = None) -> int:
        """Persist an inspection and its defects in one transaction."""
        recipe = self._recipe if recipe is None else recipe
        if recipe is not None and (recipe.name, recipe.version) != (
            result.recipe_name,
            result.recipe_version,
        ):
            raise DatabaseError("The supplied recipe does not match the inspection's recipe name and version")
        rules = recipe.rules if recipe is not None else DecisionRules()
        context = result.context
        try:
            started_at = datetime.fromtimestamp(result.started_at, UTC)
        except (OSError, OverflowError, ValueError) as exc:
            raise DatabaseError("Invalid inspection start timestamp") from exc
        reasons = list(result.reasons)
        defects: list[DefectRecord] = []
        confirmed_count = 0
        for defect in result.defects:
            confidence = float(defect.confidence)
            extra = defect.extra
            if not isfinite(confidence):
                extra = {**extra, "invalid_confidence": repr(confidence)}
                confidence = None
            elif (
                defect.source != DefectSource.SYSTEM
                and max(defect_fail_threshold(defect, rules), defect_threshold(defect, rules))
                <= confidence
                <= 1
            ):
                confirmed_count += 1
            defects.append(
                DefectRecord(
                    defect_type=defect.defect_type,
                    confidence=confidence,
                    **defect.bbox.to_dict(),
                    area_px=defect.effective_area,
                    source=defect.source,
                    roi_name=defect.roi_name,
                    extra=extra,
                )
            )

        total_ms = _measurement(result.total_ms, "total_ms", reasons)
        anomaly_score = _measurement(result.anomaly_score, "anomaly_score", reasons)
        max_confidence = _measurement(result.max_confidence(), "max_confidence", reasons)
        inspector_timings = {
            output.inspector: _measurement(output.elapsed_ms, f"{output.inspector} elapsed_ms", reasons)
            for output in result.outputs
        }
        row = Inspection(
            inspection_id=result.inspection_id,
            product_code=context.product_code,
            serial_number=context.serial_number
            if context.serial_number and context.serial_number.strip()
            else None,
            part_id=context.part_id,
            line_name=context.line_name,
            station_name=context.station_name,
            shift_code=context.shift_code,
            operator=context.operator,
            started_at=started_at,
            total_ms=total_ms,
            verdict=result.verdict,
            error_code=result.error_code,
            reasons=reasons,
            recipe_name=result.recipe_name,
            recipe_version=result.recipe_version,
            config_hash=config_hash(recipe) if recipe is not None else None,
            model_versions={
                output.inspector: output.model_version
                for output in result.outputs
                if output.model_version is not None
            },
            anomaly_score=anomaly_score,
            max_confidence=max_confidence,
            defect_count=len(defects),
            confirmed_defect_count=confirmed_count,
            image_path=result.image_path,
            result_image_path=result.result_image_path,
            simulated=context.simulated,
            inspector_timings=inspector_timings,
            defects=defects,
        )
        with self.db.session() as session:
            session.add(row)
            session.flush()
            return row.id

    def get(self, inspection_id: str) -> InspectionRow | None:
        statement = (
            select(Inspection)
            .where(Inspection.inspection_id == inspection_id)
            .options(selectinload(Inspection.defects))
        )
        with self.db.session() as session:
            row = session.scalar(statement)
            return None if row is None else _inspection_row(row)

    def query(
        self, filters: HistoryFilter = ALL_HISTORY, limit: int = 100, offset: int = 0
    ) -> list[InspectionRow]:
        if limit < 0 or offset < 0:
            raise ValueError("Limit and offset must be non-negative")
        statement = (
            select(Inspection)
            .where(*history_conditions(filters))
            .options(selectinload(Inspection.defects))
            .order_by(Inspection.started_at.desc(), Inspection.id.desc())
            .limit(limit)
            .offset(offset)
        )
        with self.db.session() as session:
            return [_inspection_row(row) for row in session.scalars(statement)]

    def count(self, filters: HistoryFilter = ALL_HISTORY) -> int:
        statement = select(func.count()).select_from(Inspection).where(*history_conditions(filters))
        with self.db.session() as session:
            return session.execute(statement).scalar_one()

    def by_serial(self, serial: str) -> list[InspectionRow]:
        statement = (
            select(Inspection)
            .where(Inspection.serial_number == serial)
            .options(selectinload(Inspection.defects))
            .order_by(Inspection.started_at, Inspection.id)
        )
        with self.db.session() as session:
            return [_inspection_row(row) for row in session.scalars(statement)]

    def add_review(self, inspection_id: str, operator: str, final_verdict: Verdict, comment: str = "") -> int:
        if final_verdict not in (Verdict.PASS, Verdict.FAIL):
            raise ValueError("An operator review must conclude with PASS or FAIL")
        with self.db.session() as session:
            inspection = session.scalar(select(Inspection).where(Inspection.inspection_id == inspection_id))
            if inspection is None or inspection.verdict != Verdict.REVIEW:
                raise DatabaseError(f"Expected an existing REVIEW inspection: {inspection_id}")
            now = datetime.now(UTC)
            review = OperatorReview(
                inspection_id=inspection.id,
                ts=now,
                operator=operator,
                final_verdict=final_verdict,
                comment=comment,
            )
            session.add(review)
            session.flush()
            session.add(
                AuditEntry(
                    ts=now,
                    actor=operator,
                    action="review",
                    entity="inspection",
                    entity_id=inspection_id,
                    details={
                        "review_id": review.id,
                        "final_verdict": Verdict(final_verdict).value,
                        "comment": comment,
                    },
                )
            )
            return review.id

    def reviews(self, inspection_id: str) -> list[ReviewRow]:
        statement = (
            select(OperatorReview)
            .join(Inspection)
            .where(Inspection.inspection_id == inspection_id)
            .order_by(OperatorReview.ts, OperatorReview.id)
        )
        with self.db.session() as session:
            return [
                ReviewRow(row.id, inspection_id, as_utc(row.ts), row.operator, row.final_verdict, row.comment)
                for row in session.scalars(statement)
            ]

    def log_event(self, level: str, component: str, code: str | int, message: str) -> int:
        row = SystemEvent(
            ts=datetime.now(UTC), level=level.upper(), component=component, code=str(code), message=message
        )
        with self.db.session() as session:
            session.add(row)
            session.flush()
            return row.id

    def events(self, limit: int = 100, level: str | None = None) -> list[EventRow]:
        if limit < 0:
            raise ValueError("Limit must be non-negative")
        statement = select(SystemEvent).order_by(SystemEvent.ts.desc(), SystemEvent.id.desc()).limit(limit)
        if level is not None:
            statement = statement.where(SystemEvent.level == level.upper())
        with self.db.session() as session:
            return [
                EventRow(row.id, as_utc(row.ts), row.level, row.component, row.code, row.message)
                for row in session.scalars(statement)
            ]

    def audit(self, actor: str, action: str, entity: str, entity_id: str, details: dict[str, Any]) -> int:
        row = AuditEntry(
            ts=datetime.now(UTC),
            actor=actor,
            action=action,
            entity=entity,
            entity_id=entity_id,
            details=details,
        )
        with self.db.session() as session:
            session.add(row)
            session.flush()
            return row.id

    def audit_entries(
        self,
        limit: int = 100,
        *,
        entity: str | None = None,
        entity_id: str | None = None,
        actor: str | None = None,
    ) -> list[AuditRow]:
        if limit < 0:
            raise ValueError("Limit must be non-negative")
        statement = select(AuditEntry).order_by(AuditEntry.ts.desc(), AuditEntry.id.desc()).limit(limit)
        for column, value in (
            (AuditEntry.entity, entity),
            (AuditEntry.entity_id, entity_id),
            (AuditEntry.actor, actor),
        ):
            if value is not None:
                statement = statement.where(column == value)
        with self.db.session() as session:
            return [
                AuditRow(
                    row.id, as_utc(row.ts), row.actor, row.action, row.entity, row.entity_id, row.details
                )
                for row in session.scalars(statement)
            ]
