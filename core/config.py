"""Application settings and station shift selection."""

import os
from datetime import datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "configs" / "app.yaml"


class ImageRetention(BaseModel):
    save_raw: Literal["all", "fail_review", "none"] = "fail_review"
    save_result: bool = True
    retention_days: int = Field(30, ge=0)


class Shift(BaseModel):
    code: str = Field(min_length=1)
    start: time
    end: time


def _default_shifts() -> list[Shift]:
    return [
        Shift(code="A", start=time(6), end=time(14)),
        Shift(code="B", start=time(14), end=time(22)),
        Shift(code="C", start=time(22), end=time(6)),
    ]


class CameraConfig(BaseModel):
    kind: Literal["file", "folder", "video", "webcam", "rtsp", "sim", "genicam"] = "sim"
    source: str | int | None = None
    fps: float = Field(10.0, gt=0, allow_inf_nan=False)
    timeout_s: float = Field(2.0, gt=0, allow_inf_nan=False)


class PlcConfig(BaseModel):
    mode: Literal["sim", "real"] = "sim"
    host: str = "127.0.0.1"
    port: int = Field(5020, ge=1, le=65535)
    unit_id: int = Field(1, ge=0, le=255)
    poll_ms: int = Field(50, gt=0)
    heartbeat_timeout_ms: int = Field(1000, gt=0)
    inspection_timeout_ms: int = Field(5000, gt=0)
    allow_real_device: bool = False

    @model_validator(mode="after")
    def _require_opt_in(self) -> "PlcConfig":
        if self.mode == "real" and not self.allow_real_device:
            raise ValueError("PLC mode 'real' requires allow_real_device: true")
        return self


class AppConfig(BaseModel):
    db_url: str = Field("sqlite:///data/smartaoi.db", min_length=1)
    data_dir: Path = Path("data")
    images: ImageRetention = Field(default_factory=ImageRetention)
    language: Literal["vi", "en"] = "vi"
    theme: Literal["dark", "light"] = "dark"
    timezone: str = "Asia/Ho_Chi_Minh"
    line_name: str = "LINE-SIM-01"
    station_name: str = "AOI-01"
    shifts: list[Shift] = Field(default_factory=_default_shifts, min_length=1)
    active_recipe: str = "deeppcb_demo"
    camera: CameraConfig = Field(default_factory=CameraConfig)
    plc: PlcConfig = Field(default_factory=PlcConfig)

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Use a valid IANA time zone") from None
        return value

    @model_validator(mode="after")
    def _check_shifts(self) -> "AppConfig":
        shifts = sorted(self.shifts, key=lambda shift: shift.start)
        if (
            len({shift.code for shift in shifts}) != len(shifts)
            or len({shift.start for shift in shifts}) != len(shifts)
            or any(shift.start.tzinfo or shift.end.tzinfo for shift in shifts)
            or any(
                shift.end != following.start
                for shift, following in zip(shifts, shifts[1:] + shifts[:1], strict=True)
            )
        ):
            raise ValueError("Shifts must cover the local day without gaps, overlaps, or duplicate codes")
        return self

    def shift_for(self, when: datetime) -> str:
        """Return the factory shift for an instant, accepting host-local naive times."""
        return self.shift_period(when)[1]

    @property
    def factory_zone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def shift_period(self, when: datetime) -> tuple[datetime, str]:
        """Return the configured local start and code of the shift covering an instant."""
        local = when.astimezone(self.factory_zone)
        shift = _shift_at(local.time(), self.shifts)
        day = local.date() - timedelta(days=int(local.time() < shift.start))
        return datetime.combine(day, shift.start, self.factory_zone), shift.code


def shift_for(when: datetime, shifts: list[Shift] | None = None) -> str:
    """Choose a shift from the wall time represented by the supplied datetime."""
    schedule = _default_shifts() if shifts is None else shifts
    return _shift_at(when.time(), schedule).code


def _shift_at(current: time, schedule: list[Shift]) -> Shift:
    selected = max(
        (shift for shift in schedule if shift.start <= current),
        key=lambda shift: shift.start,
        default=None,
    )
    return selected if selected is not None else max(schedule, key=lambda shift: shift.start)


def load_config(path: Path | None = None) -> AppConfig:
    if path is None and _DEFAULT_PATH.is_file():
        path = _DEFAULT_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else {}
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected an app configuration mapping in {path}")
    for key, env in (("db_url", "SMARTAOI_DB_URL"), ("data_dir", "SMARTAOI_DATA_DIR")):
        if env in os.environ:
            data[key] = os.environ[env]
    return AppConfig.model_validate(data)


def save_config(cfg: AppConfig, path: Path) -> None:
    cfg = AppConfig.model_validate(cfg.model_dump(mode="json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            yaml.safe_dump(cfg.model_dump(mode="json"), stream, sort_keys=False, allow_unicode=True)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
