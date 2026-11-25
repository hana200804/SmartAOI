"""Audit: every metric-like number in the docs must exist in a JSON report.

Collects all numeric values from evaluation/reports/*.json and benchmarks/reports/*.json,
then scans Markdown files for decimals / percentages and lists those with no matching
report value (tolerance follows the number of printed decimals). Unmatched numbers are
not necessarily wrong (dates, versions, counts from commands) — they are a review list.

    .venv/bin/python scripts/check_doc_numbers.py README.md docs/CV_PORTFOLIO.md ...
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![\w.,/-])(\d{1,3}(?:[.,]\d{1,4}))\s?(%?)(?![\w.]*\d)")


def report_values() -> list[float]:
    vals: list[float] = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            vals.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for f in [*ROOT.glob("evaluation/reports/*.json"), *ROOT.glob("benchmarks/reports/*.json")]:
        try:
            walk(json.loads(f.read_text()))
        except (OSError, ValueError) as e:  # a broken report must be visible, not skipped
            print(f"WARNING: cannot read {f}: {e}", file=sys.stderr)
    return vals


def matches(text: str, pct: bool, vals: list[float]) -> bool:
    t = text.replace(",", ".")
    dec = len(t.split(".")[1]) if "." in t else 0
    v = float(t)
    tol = 0.5 * 10**-dec + 1e-9
    cands = [v / 100.0, v] if pct else [v, v / 100.0]
    scale = [100.0, 1.0] if pct else [1.0, 100.0]
    return any(abs(x * s - c * s) <= tol for c, s in zip(cands, scale, strict=True) for x in vals)


def main(paths: list[str]) -> int:
    vals = report_values()
    bad = 0
    for p in paths:
        for i, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip().startswith(("```", "    ")) or "http" in line and "](" not in line:
                continue
            for m in NUM.finditer(line):
                if not matches(m.group(1), bool(m.group(2)), vals):
                    bad += 1
                    print(f"{p}:{i}: {m.group(0).strip()!r}  | {line.strip()[:140]}")
    print(f"\n{bad} unmatched number(s) to review")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
