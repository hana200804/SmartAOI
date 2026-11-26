"""Tiny i18n layer (vi default, en). Each page module registers its own strings, so
no two workers edit the same dictionary:

    from app.gui.i18n import register, tr
    register({"live.start": ("Bắt đầu", "Start")})
    button.setText(tr("live.start"))
"""

from __future__ import annotations

from collections.abc import Callable

_LANG = "vi"
_STRINGS: dict[str, tuple[str, str]] = {}
_LISTENERS: list[Callable[[str], None]] = []

register_strings_common = {
    "app.title": ("SmartAOI — Hệ thống kiểm tra quang học AI", "SmartAOI — AI Optical Inspection"),
    "app.simulated": ("MÔ PHỎNG", "SIMULATED"),
    "nav.overview": ("Tổng quan", "Overview"),
    "nav.live": ("Kiểm tra trực tiếp", "Live inspection"),
    "nav.batch": ("Kiểm tra hàng loạt", "Batch inspection"),
    "nav.history": ("Lịch sử", "History"),
    "nav.analytics": ("Phân tích chất lượng", "Quality analytics"),
    "nav.recipes": ("Công thức kiểm tra", "Recipes"),
    "nav.models": ("Quản lý model", "Models"),
    "nav.camera": ("Camera", "Camera"),
    "nav.plc": ("PLC", "PLC"),
    "nav.logs": ("Nhật ký hệ thống", "System log"),
    "nav.settings": ("Cài đặt", "Settings"),
    "status.camera": ("Camera", "Camera"),
    "status.plc": ("PLC", "PLC"),
    "status.model": ("Model", "Model"),
    "status.recipe": ("Công thức", "Recipe"),
    "verdict.PASS": ("ĐẠT", "PASS"),
    "verdict.FAIL": ("LỖI", "FAIL"),
    "verdict.REVIEW": ("XEM LẠI", "REVIEW"),
    "common.error": ("Lỗi", "Error"),
    "common.page_failed": ("Không tải được trang", "Page failed to load"),
}


def register(strings: dict[str, tuple[str, str]]) -> None:
    _STRINGS.update(strings)


register(register_strings_common)


def tr(key: str, **fmt) -> str:
    vi_en = _STRINGS.get(key)
    if vi_en is None:
        return key
    text = vi_en[0] if _LANG == "vi" else vi_en[1]
    return text.format(**fmt) if fmt else text


def language() -> str:
    return _LANG


def set_language(lang: str) -> None:
    global _LANG
    if lang not in ("vi", "en") or lang == _LANG:
        return
    _LANG = lang
    for fn in list(_LISTENERS):
        fn(lang)


def on_language_changed(fn: Callable[[str], None]) -> None:
    _LISTENERS.append(fn)
