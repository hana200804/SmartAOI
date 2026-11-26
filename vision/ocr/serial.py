"""Validate serial numbers and resolve evidence from codes and OCR."""

import re
from dataclasses import dataclass, field
from itertools import combinations
from string import ascii_uppercase, digits, punctuation
from typing import Literal, TypeAlias

from vision.ocr.codes import CodeResult
from vision.ocr.text_ocr import TextLine

SerialSource: TypeAlias = Literal["qr", "barcode", "text"]
_CONFUSIONS = dict(zip("O0I1S5B8", "0O1I5S8B", strict=True))


@dataclass(frozen=True)
class SerialPolicy:
    """Full-match patterns for one product's serial numbers."""

    patterns: list[str | re.Pattern[str]] = field(
        default_factory=lambda: [r"[A-Z]{2,8}[-_]?[0-9]{4,}", r"[0-9]{6,}"]
    )
    prefer: Literal["code", "text"] = "code"

    def __post_init__(self) -> None:
        if self.prefer not in ("code", "text"):
            raise ValueError("Serial preference must be 'code' or 'text'")
        for pattern in self.patterns:
            re.compile(pattern)


@dataclass(frozen=True)
class SerialRead:
    serial: str | None = None
    source: SerialSource | None = None
    raw: str | None = None
    score: float | None = None
    reason: str | None = None


def _normalized(raw: str) -> str:
    return "".join(raw.split()).upper()


def _requires_other_class(pattern: re.Pattern[str], value: str, index: int) -> bool:
    other_chars = (ascii_uppercase if value[index] in digits else digits) + punctuation
    return not any(pattern.fullmatch(value[:index] + char + value[index + 1 :]) for char in other_chars)


def _ocr_matches(value: str, patterns: list[re.Pattern[str]]) -> tuple[set[str], bool]:
    if any(pattern.fullmatch(value) for pattern in patterns):
        return {value}, True
    positions = [index for index, char in enumerate(value) if char in _CONFUSIONS]
    if not patterns or not positions:
        return set(), True
    matches: set[str] = set()
    attempts = 0
    for count in range(1, len(positions) + 1):
        for changed in combinations(positions, count):
            # shortcut: bound ambiguous substitutions, use a product parser for longer ambiguous labels.
            attempts += 1
            if attempts > 4096:
                return matches, False
            chars = list(value)
            for index in changed:
                chars[index] = _CONFUSIONS[value[index]]
            candidate = "".join(chars)
            if any(
                p.fullmatch(candidate)
                and all(_requires_other_class(p, candidate, index) for index in changed)
                for p in patterns
            ):
                matches.add(candidate)
                if len(matches) > 1:
                    return matches, True
    return matches, True


def extract_serial(codes: list[CodeResult], text_lines: list[TextLine], policy: SerialPolicy) -> SerialRead:
    """Resolve serial evidence, giving a unique valid code priority over OCR."""
    patterns = [re.compile(pattern) for pattern in policy.patterns]
    from_codes: dict[str, SerialRead] = {}
    for code in codes:
        serial = _normalized(code.text)
        if serial and any(pattern.fullmatch(serial) for pattern in patterns):
            from_codes.setdefault(serial, SerialRead(serial, code.kind, code.text, code.confidence))
    if len(from_codes) > 1:
        return SerialRead(reason="ambiguous_codes")
    code_read = next(iter(from_codes.values()), None)
    if code_read and policy.prefer == "code":
        return code_read

    from_text: dict[str, SerialRead] = {}
    complete = True
    for line in text_lines:
        value = _normalized(line.text)
        if not value:
            continue
        matches, resolved = _ocr_matches(value, patterns)
        complete &= resolved
        for serial in matches:
            existing = from_text.get(serial)
            if existing is None or existing.score is None or line.score > existing.score:
                from_text[serial] = SerialRead(serial, "text", line.text, line.score)
    if code_read:
        if complete and len(from_text) == 1 and code_read.serial in from_text:
            return from_text[code_read.serial]
        return code_read
    if len(from_text) > 1:
        return SerialRead(reason="ambiguous_text")
    if not complete:
        return SerialRead(reason="normalization_limit")
    return next(iter(from_text.values()), SerialRead(reason="serial_not_found"))
