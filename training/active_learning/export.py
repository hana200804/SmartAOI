"""Export inspection images and machine pre-labels for review in LabelMe."""

import argparse
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from core.errors import SmartAOIError
from core.models import DefectSource, Verdict
from database.repository import HistoryFilter, InspectionRepository, InspectionRow
from database.session import as_utc, create_db
from scripts.prepare_deeppcb_yolo import Label, normalize_box, write_labels
from training.active_learning._formats import IMAGE_SUFFIXES, image_size, read_data_config, sha256, write_json

logger = logging.getLogger(__name__)


def _history(repo: InspectionRepository, filters: HistoryFilter) -> Iterator[InspectionRow]:
    page_size = 200
    offset = 0
    while rows := repo.query(filters, limit=page_size, offset=offset):
        yield from rows
        if len(rows) < page_size:
            break
        offset += len(rows)


def _prelabels(
    row: InspectionRow, class_ids: dict[str, int], width: int, height: int
) -> tuple[list[Label], list[dict[str, Any]], list[dict[str, Any]]]:
    labels, shapes, skipped = [], [], []
    for defect in row.defects:
        name = defect.defect_type
        metadata = {
            "defect_type": name,
            "confidence": defect.confidence,
            "source": defect.source.value,
            "bbox": defect.bbox.to_dict(),
        }
        if defect.source == DefectSource.SYSTEM or name not in class_ids:
            skipped.append({**metadata, "reason": "outside_detector_classes"})
            continue
        box = defect.bbox.xyxy
        try:
            label = normalize_box(class_ids[name], box, width, height)
        except ValueError:
            skipped.append({**metadata, "reason": "invalid_box"})
            continue
        labels.append(label)
        x1, y1, x2, y2 = box
        shapes.append(
            {
                "label": name,
                "points": [[x1, y1], [x2, y2]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
                "description": f"Machine pre-label ({defect.source.value}, confidence={defect.confidence})",
            }
        )
    return labels, shapes, skipped


def export_inspections(
    repo: InspectionRepository,
    data_yaml: Path,
    output: Path,
    *,
    verdict: Verdict | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    recipe: str | None = None,
    recipe_version: str | None = None,
    image_root: Path = Path("."),
) -> dict[str, Any]:
    """Export REVIEW and any operator overrides by default, or filter by machine verdict."""
    if start is not None and end is not None and as_utc(start) >= as_utc(end):
        raise ValueError("Start must precede end")
    _, names = read_data_config(data_yaml)
    class_ids = {name: index for index, name in enumerate(names)}
    manifest: dict[str, Any] = {
        "prelabels_machine_generated": True,
        "class_names": list(names),
        "inspections": [],
        "skipped": [],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    with TemporaryDirectory(prefix=".export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        for row in _history(repo, HistoryFilter(start=start, end=end, verdict=verdict)):
            if recipe is not None and row.recipe_name != recipe:
                continue
            if recipe_version is not None and row.recipe_version != recipe_version:
                continue
            reviews = repo.reviews(row.inspection_id)
            operator_verdict = reviews[-1].final_verdict if reviews else None
            if (
                verdict is None
                and row.verdict != Verdict.REVIEW
                and (operator_verdict is None or operator_verdict == row.verdict)
            ):
                continue
            if not row.image_path:
                manifest["skipped"].append({"inspection_id": row.inspection_id, "reason": "no_source_image"})
                continue
            source = image_root / row.image_path
            if not source.is_file() or source.suffix.lower() not in IMAGE_SUFFIXES:
                manifest["skipped"].append(
                    {"inspection_id": row.inspection_id, "reason": "missing_or_unsupported_image"}
                )
                continue
            stem = f"inspection_{row.id}"
            image = staging / (stem + source.suffix.lower())
            try:
                copyfile(source, image)
            except FileNotFoundError:
                image.unlink(missing_ok=True)
                manifest["skipped"].append({"inspection_id": row.inspection_id, "reason": "no_source_image"})
                continue
            try:
                width, height = image_size(image)
            except SmartAOIError:
                image.unlink()
                manifest["skipped"].append({"inspection_id": row.inspection_id, "reason": "unreadable_image"})
                continue
            labels, shapes, skipped = _prelabels(row, class_ids, width, height)
            write_labels(staging / f"{stem}.txt", labels)
            write_json(
                staging / f"{stem}.json",
                {
                    "flags": {"reviewed": False},
                    "smartaoi_machine_prelabel": True,
                    "shapes": shapes,
                    "imagePath": image.name,
                    "imageData": None,
                    "imageHeight": height,
                    "imageWidth": width,
                },
            )
            manifest["inspections"].append(
                {
                    "inspection_id": row.inspection_id,
                    "serial_number": row.serial_number,
                    "recipe_name": row.recipe_name,
                    "recipe_version": row.recipe_version,
                    "started_at": row.started_at.isoformat(),
                    "verdict": row.verdict.value,
                    "operator_final_verdict": operator_verdict.value if operator_verdict else None,
                    "model_versions": row.model_versions,
                    "simulated": row.simulated,
                    "error_code": row.error_code,
                    "image_path": image.name,
                    "image_sha256": sha256(image),
                    "labelme_path": f"{stem}.json",
                    "yolo_path": f"{stem}.txt",
                    "skipped_defects": skipped,
                }
            )
        (staging / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        write_json(staging / "manifest.json", manifest)
        staging.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-url", default="sqlite:///data/smartaoi.db", help="SQLAlchemy database URL")
    parser.add_argument(
        "--data", required=True, type=Path, help="YOLO data.yaml with the detector class order"
    )
    parser.add_argument("--output", required=True, type=Path, help="New labeling folder")
    parser.add_argument("--verdict", type=Verdict, choices=list(Verdict), metavar="{REVIEW,FAIL,PASS}")
    parser.add_argument(
        "--start", type=datetime.fromisoformat, help="Inclusive ISO date or datetime (UTC if naive)"
    )
    parser.add_argument(
        "--end", type=datetime.fromisoformat, help="Exclusive ISO date or datetime (UTC if naive)"
    )
    parser.add_argument("--recipe", help="Exact recipe name")
    parser.add_argument("--recipe-version", help="Exact recipe version")
    parser.add_argument("--image-root", type=Path, default=Path("."), help="Base for relative image paths")
    args = parser.parse_args()
    try:
        db = create_db(args.db_url)
        try:
            manifest = export_inspections(
                InspectionRepository(db),
                args.data,
                args.output,
                verdict=args.verdict,
                start=args.start,
                end=args.end,
                recipe=args.recipe,
                recipe_version=args.recipe_version,
                image_root=args.image_root,
            )
        finally:
            db.close()
    except (OSError, SmartAOIError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    logger.info(
        "Exported %d inspections to %s (%d skipped)",
        len(manifest["inspections"]),
        args.output,
        len(manifest["skipped"]),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
