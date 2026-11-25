"""Configuration and the shift schedule."""

from datetime import UTC, datetime, time
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import AppConfig, load_config, save_config, shift_for


def test_default_yaml_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SMARTAOI_DB_URL", raising=False)
    monkeypatch.delenv("SMARTAOI_DATA_DIR", raising=False)
    cfg = load_config()
    assert cfg == AppConfig()
    assert cfg.language == "vi"
    assert cfg.timezone == "Asia/Ho_Chi_Minh"
    assert cfg.db_url == "sqlite:///data/smartaoi.db"
    assert cfg.plc.mode == "sim"
    path = tmp_path / "cấu hình" / "app.yaml"
    save_config(cfg, path)
    assert load_config(path) == cfg


def test_environment_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "app.yaml"
    path.write_text("db_url: sqlite:///one.db\ndata_dir: data\n", encoding="utf-8")
    monkeypatch.setenv("SMARTAOI_DB_URL", "sqlite:///two.db")
    monkeypatch.setenv("SMARTAOI_DATA_DIR", str(tmp_path / "dữ liệu"))
    cfg = load_config(path)
    assert cfg.db_url == "sqlite:///two.db"
    assert cfg.data_dir == tmp_path / "dữ liệu"


def test_real_plc_requires_enable_flag(tmp_path: Path) -> None:
    path = tmp_path / "app.yaml"
    path.write_text("plc: {mode: real}\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="allow_real_device"):
        load_config(path)
    path.write_text("plc: {mode: real, allow_real_device: true}\n", encoding="utf-8")
    assert load_config(path).plc.mode == "real"


@pytest.mark.parametrize(
    ("wall", "code"),
    [
        (time(0), "C"),
        (time(5, 59), "C"),
        (time(6), "A"),
        (time(13, 59), "A"),
        (time(14), "B"),
        (time(21, 59), "B"),
        (time(22), "C"),
        (time(23, 59), "C"),
    ],
)
def test_default_shift_boundaries(wall: time, code: str) -> None:
    when = datetime.combine(datetime(2026, 1, 1).date(), wall)
    assert shift_for(when) == code
    config = AppConfig()
    assert config.shift_for(when.replace(tzinfo=config.factory_zone)) == code


def test_shift_schedule_must_cover_whole_day() -> None:
    with pytest.raises(ValidationError, match="cover"):
        AppConfig.model_validate({"shifts": [{"code": "A", "start": "06:00", "end": "14:00"}]})


def test_factory_zone_selects_shift_from_utc_instant() -> None:
    when = datetime(2026, 1, 1, 18, 30, tzinfo=UTC)
    config = AppConfig()
    assert config.shift_period(when) == (datetime(2026, 1, 1, 22, tzinfo=config.factory_zone), "C")
    assert AppConfig(timezone="UTC").shift_for(when) == "B"


def test_rejects_invalid_timezone() -> None:
    with pytest.raises(ValidationError, match="valid IANA time zone"):
        AppConfig(timezone="Invalid/Factory")
