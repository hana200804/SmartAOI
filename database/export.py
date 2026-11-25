"""Export inspection history and reporting aggregates."""

import csv
import json
from collections.abc import Iterable
from dataclasses import fields
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from database.kpi import KpiSummary
from database.repository import InspectionRow

_HISTORY_FIELDS = tuple(field.name for field in fields(InspectionRow))


def _history_values(row: InspectionRow) -> list[Any]:
    values = dict(vars(row))
    values.update(
        started_at=row.started_at.isoformat(),
        verdict=row.verdict.value,
        defects=[defect.to_dict() for defect in row.defects],
    )
    return [
        json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (list, dict)) else value
        for value in (values[key] for key in _HISTORY_FIELDS)
    ]


def _csv_cell(value: Any) -> Any:
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    return value


def export_csv(rows: Iterable[InspectionRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_HISTORY_FIELDS)
        writer.writerows([_csv_cell(value) for value in _history_values(row)] for row in rows)


def _populate(sheet: Worksheet, header: Iterable[str], rows: Iterable[Iterable[Any]]) -> None:
    sheet.append(list(header))
    for values in rows:
        sheet.append(list(values))
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="234A6E")
    sheet.freeze_panes = "A2"
    for index, column in enumerate(sheet.columns, start=1):
        width = max((len(str(cell.value)) for cell in column if cell.value is not None), default=0)
        sheet.column_dimensions[get_column_letter(index)].width = min(width + 3, 60)


def export_excel(
    rows: Iterable[InspectionRow], kpi: KpiSummary, pareto: Iterable[tuple[str, int, float]], path: Path
) -> None:
    workbook = Workbook()
    history = workbook.active
    history.title = "History"
    _populate(history, _HISTORY_FIELDS, (_history_values(row) for row in rows))

    summary = workbook.create_sheet("KPI")
    _populate(summary, ("metric", "value"), ((field.name, getattr(kpi, field.name)) for field in fields(kpi)))
    for name, value in summary.iter_rows(min_row=2, max_col=2):
        if name.value in {"pass_rate", "defect_rate", "review_rate", "fpy"}:
            value.number_format = "0.00%"
    distribution = workbook.create_sheet("Pareto")
    _populate(distribution, ("defect_type", "count", "cumulative_pct"), pareto)
    for (cell,) in distribution.iter_rows(min_row=2, min_col=3, max_col=3):
        cell.number_format = '0.00"%"'
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
