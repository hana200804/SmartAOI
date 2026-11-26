"""Portable SQLAlchemy mappings for the inspection database."""

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, Enum, ForeignKey, Index, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from core.models import DefectSource, Verdict


class Base(DeclarativeBase):
    pass


class SchemaVersion(Base):
    __tablename__ = "schema_version"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    version: Mapped[int]


class Inspection(Base):
    __tablename__ = "inspections"
    __table_args__ = (Index("ix_inspections_serial_started_at", "serial_number", "started_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[str] = mapped_column(String(32), unique=True)
    product_code: Mapped[str]
    serial_number: Mapped[str | None] = mapped_column(index=True)
    part_id: Mapped[int | None] = mapped_column(BigInteger)
    line_name: Mapped[str]
    station_name: Mapped[str]
    shift_code: Mapped[str]
    operator: Mapped[str]
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    total_ms: Mapped[float | None]
    verdict: Mapped[Verdict] = mapped_column(
        Enum(Verdict, native_enum=False, create_constraint=True, name="inspection_verdict"), index=True
    )
    error_code: Mapped[int]
    reasons: Mapped[list[str]] = mapped_column(JSON)
    recipe_name: Mapped[str]
    recipe_version: Mapped[str]
    config_hash: Mapped[str | None] = mapped_column(String(12))
    model_versions: Mapped[dict[str, str]] = mapped_column(JSON)
    anomaly_score: Mapped[float | None]
    max_confidence: Mapped[float | None]
    defect_count: Mapped[int]
    confirmed_defect_count: Mapped[int]
    image_path: Mapped[str | None] = mapped_column(Text)
    result_image_path: Mapped[str | None] = mapped_column(Text)
    simulated: Mapped[bool]
    inspector_timings: Mapped[dict[str, float | None]] = mapped_column(JSON)

    defects: Mapped[list["DefectRecord"]] = relationship(
        cascade="all, delete-orphan", passive_deletes=True, order_by="DefectRecord.id", lazy="raise"
    )


class DefectRecord(Base):
    __tablename__ = "defects"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    defect_type: Mapped[str] = mapped_column(index=True)
    confidence: Mapped[float | None]
    x: Mapped[int]
    y: Mapped[int]
    w: Mapped[int]
    h: Mapped[int]
    area_px: Mapped[int]
    source: Mapped[DefectSource] = mapped_column(
        Enum(DefectSource, native_enum=False, values_callable=lambda enum: [item.value for item in enum])
    )
    roi_name: Mapped[str | None]
    extra: Mapped[dict[str, Any]] = mapped_column(JSON)


class AuditEntry(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    actor: Mapped[str]
    action: Mapped[str]
    entity: Mapped[str]
    entity_id: Mapped[str]
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


class SystemEvent(Base):
    __tablename__ = "system_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    level: Mapped[str]
    component: Mapped[str]
    code: Mapped[str]
    message: Mapped[str] = mapped_column(Text)


class OperatorReview(Base):
    __tablename__ = "operator_reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id", ondelete="CASCADE"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    operator: Mapped[str]
    final_verdict: Mapped[Verdict] = mapped_column(
        Enum(Verdict, native_enum=False, create_constraint=True, name="review_verdict")
    )
    comment: Mapped[str] = mapped_column(Text)
