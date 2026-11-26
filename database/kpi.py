"""Reporting aggregates over the history filters."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from math import ceil, floor
from typing import Literal

from sqlalchemy import Date, String, Time, case, cast, func, select
from sqlalchemy.orm import aliased
from sqlalchemy.sql.elements import ColumnElement

from core.config import AppConfig
from core.models import Verdict
from database.models import DefectRecord, Inspection
from database.repository import ALL_HISTORY, HistoryFilter, history_conditions
from database.session import Database, as_utc


@dataclass(frozen=True)
class KpiSummary:
    total: int
    pass_count: int
    fail_count: int
    review_count: int
    pass_rate: float
    defect_rate: float
    review_rate: float
    mean_total_ms: float
    p95_total_ms: float
    throughput: float
    fpy: float | None


def _verdict_counts() -> tuple[ColumnElement[int], ColumnElement[int], ColumnElement[int]]:
    return (
        func.count(case((Inspection.verdict == Verdict.PASS, 1))),
        func.count(case((Inspection.verdict == Verdict.FAIL, 1))),
        func.count(case((Inspection.verdict == Verdict.REVIEW, 1))),
    )


class KpiCalculator:
    def __init__(self, db: Database, *, config: AppConfig | None = None) -> None:
        self.db = db
        self._shifts = sorted(
            (AppConfig() if config is None else config).shifts, key=lambda shift: shift.start
        )

    def summary(self, filters: HistoryFilter = ALL_HISTORY) -> KpiSummary:
        conditions = history_conditions(filters)
        summary = select(
            func.count(Inspection.id),
            *_verdict_counts(),
            func.count(case((Inspection.confirmed_defect_count > 0, 1))),
            func.count(Inspection.total_ms),
            func.avg(Inspection.total_ms),
            func.min(Inspection.started_at),
            func.max(Inspection.started_at),
        ).where(*conditions)
        serials = (
            select(Inspection.serial_number)
            .where(*conditions, func.trim(Inspection.serial_number) != "")
            .distinct()
            .subquery()
        )
        previous = aliased(Inspection)
        first_verdict = (
            select(previous.verdict)
            .where(previous.serial_number == serials.c.serial_number)
            .order_by(previous.started_at, previous.id)
            .limit(1)
        )
        if filters.simulated is not None:
            first_verdict = first_verdict.where(previous.simulated == filters.simulated)
        fpy_counts = select(
            func.count(), func.count(case((first_verdict.scalar_subquery() == Verdict.PASS, 1)))
        ).select_from(
            serials,
        )
        with self.db.session() as session:
            total, passed, failed, reviewed, defective, measured, mean, first, last = session.execute(
                summary
            ).one()
            if not total:
                return KpiSummary(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None)
            serial_count, first_passes = session.execute(fpy_counts).one()
            p95 = 0.0
            if measured:
                index = (measured - 1) * 0.95
                lower, upper = floor(index), ceil(index)
                values = session.scalars(
                    select(Inspection.total_ms)
                    .where(*conditions, Inspection.total_ms.is_not(None))
                    .order_by(Inspection.total_ms)
                    .offset(lower)
                    .limit(upper - lower + 1)
                ).all()
                p95 = values[0] + (values[-1] - values[0]) * (index - lower)

        hours = (as_utc(filters.end or last) - as_utc(filters.start or first)).total_seconds() / 3600
        return KpiSummary(
            total=total,
            pass_count=passed,
            fail_count=failed,
            review_count=reviewed,
            pass_rate=passed / total,
            defect_rate=defective / total,
            review_rate=reviewed / total,
            mean_total_ms=mean if mean is not None else 0.0,
            p95_total_ms=p95,
            throughput=total / hours if hours > 0 else 0.0,
            fpy=first_passes / serial_count if serial_count else None,
        )

    def pareto(self, filters: HistoryFilter = ALL_HISTORY) -> list[tuple[str, int, float]]:
        count = func.count(DefectRecord.id)
        statement = (
            select(DefectRecord.defect_type, count)
            .join(Inspection)
            .where(*history_conditions(filters))
            .group_by(DefectRecord.defect_type)
            .order_by(count.desc(), DefectRecord.defect_type)
        )
        if filters.defect_type is not None:
            statement = statement.where(DefectRecord.defect_type == filters.defect_type)
        with self.db.session() as session:
            counts = session.execute(statement).all()
        total = sum(count for _, count in counts)
        cumulative = 0
        result = []
        for kind, count in counts:
            cumulative += count
            result.append((kind, count, 100 * cumulative / total))
        return result

    def trend(
        self, filters: HistoryFilter = ALL_HISTORY, bucket: Literal["hour", "day", "shift"] = "hour"
    ) -> list[tuple[datetime, int, int, int, int]]:
        conditions = history_conditions(filters)
        counts = (func.count(Inspection.id), *_verdict_counts())
        sqlite = self.db.engine.dialect.name == "sqlite"
        timestamp = (
            cast(Inspection.started_at, String) if sqlite else func.timezone("UTC", Inspection.started_at)
        )
        if bucket in ("hour", "day"):
            if sqlite:
                period = func.substr(timestamp, 1, 13 if bucket == "hour" else 10)
            else:
                period = func.date_trunc(bucket, timestamp)
            statement = select(period, *counts).where(*conditions).group_by(period).order_by(period)
            with self.db.session() as session:
                return [
                    (
                        as_utc(datetime.fromisoformat(start) if isinstance(start, str) else start),
                        total,
                        passed,
                        failed,
                        reviewed,
                    )
                    for start, total, passed, failed, reviewed in session.execute(statement)
                ]
        if bucket != "shift":
            raise ValueError(f"Unsupported trend bucket: {bucket!r}")

        if sqlite:
            wall_date = func.substr(timestamp, 1, 10)
            previous_date = func.date(wall_date, "-1 day")
            wall_time = func.substr(timestamp, 12, 15)
            starts = [shift.start.isoformat(timespec="microseconds") for shift in self._shifts]
        else:
            wall_date = cast(timestamp, Date)
            previous_date = wall_date - 1
            wall_time = cast(timestamp, Time)
            starts = [shift.start for shift in self._shifts]
        period_date = case((wall_time < starts[0], previous_date), else_=wall_date)
        shift_index = case(
            *((wall_time >= starts[index], index) for index in reversed(range(len(starts)))),
            else_=len(starts) - 1,
        )
        statement = (
            select(period_date, shift_index, *counts).where(*conditions).group_by(period_date, shift_index)
        )
        with self.db.session() as session:
            return sorted(
                (
                    datetime.combine(
                        date.fromisoformat(day) if isinstance(day, str) else day,
                        self._shifts[index].start,
                        UTC,
                    ),
                    total,
                    passed,
                    failed,
                    reviewed,
                )
                for day, index, total, passed, failed, reviewed in session.execute(statement)
            )
