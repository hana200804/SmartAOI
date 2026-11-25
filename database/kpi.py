"""Reporting aggregates over the history filters."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ceil, floor
from typing import Literal

from sqlalchemy import case, func, select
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
    throughput: float | None
    fpy: float | None


def _verdict_counts() -> tuple[ColumnElement[int], ColumnElement[int], ColumnElement[int]]:
    return (
        func.count(case((Inspection.verdict == Verdict.PASS, 1))),
        func.count(case((Inspection.verdict == Verdict.FAIL, 1))),
        func.count(case((Inspection.verdict == Verdict.REVIEW, 1))),
    )


_MIN_THROUGHPUT_SPAN = timedelta(minutes=10)


class KpiCalculator:
    def __init__(self, db: Database, *, config: AppConfig | None = None) -> None:
        self.db = db
        self._config = AppConfig() if config is None else config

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
                return KpiSummary(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None)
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

        span = as_utc(filters.end or last) - as_utc(filters.start or first)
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
            throughput=total * 3600 / span.total_seconds() if span >= _MIN_THROUGHPUT_SPAN else None,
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
        """Count verdicts by local hour, calendar day, or configured shift start."""
        if bucket not in ("hour", "day", "shift"):
            raise ValueError(f"Unsupported trend bucket: {bucket!r}")

        zone = self._config.factory_zone
        statement = select(Inspection.started_at, Inspection.verdict).where(*history_conditions(filters))
        counts: dict[datetime, Counter[Verdict]] = defaultdict(Counter)
        with self.db.session() as session:
            for timestamp, verdict in session.execute(statement.execution_options(yield_per=1000)):
                local = as_utc(timestamp).astimezone(zone)
                if bucket == "hour":
                    start = local.replace(minute=0, second=0, microsecond=0)
                elif bucket == "day":
                    start = local.replace(hour=0, minute=0, second=0, microsecond=0, fold=0)
                else:
                    start, _ = self._config.shift_period(local)
                # Distinguish the two occurrences of an hour when clocks turn back.
                counts[start.astimezone(UTC)][verdict] += 1

        return [
            (
                start.astimezone(zone),
                values.total(),
                values[Verdict.PASS],
                values[Verdict.FAIL],
                values[Verdict.REVIEW],
            )
            for start, values in sorted(counts.items())
        ]
