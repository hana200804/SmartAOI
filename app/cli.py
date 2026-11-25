"""SmartAOI command line.

smartaoi gui                                  # desktop HMI
smartaoi demo --line deeppcb --units 30       # headless simulated line (PLC sim + camera sim)
smartaoi inspect path/to/image.jpg --recipe deeppcb_demo --fov 00041000
smartaoi batch path/to/folder --recipe deeppcb_demo
smartaoi report --out reports/history.xlsx
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LINES = {
    "deeppcb": ("deeppcb_demo", ROOT / "datasets/processed/demo_deeppcb/manifest.json"),
    "visa": ("visa_pcb1_demo", ROOT / "datasets/processed/demo_visa_pcb1/manifest.json"),
}


def _setup_logging(verbose: bool) -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(ROOT / "logs" / "smartaoi.log", encoding="utf-8"),
        ],
    )


def make_line_source(line: str, *, loop: bool = True, seed: int = 0, faults: float = 0.0):
    from industrial.camera.sim_source import DatasetConveyorSource
    from scripts.build_demo_assets import load_manifest

    recipe, manifest = LINES[line]
    if not manifest.exists():
        raise SystemExit(
            f"Demo assets missing: run  .venv/bin/python scripts/build_demo_assets.py  ({manifest})"
        )
    items = load_manifest(manifest)
    src = DatasetConveyorSource(items, seed=seed, loop=loop, p_timeout=faults / 2, p_corrupt=faults / 2)
    return recipe, src


def cmd_demo(a: argparse.Namespace) -> int:
    from app.services.app_context import AppContext
    from app.services.line_runner import LineRunner

    ctx = AppContext(operator=a.operator)
    recipe_name, source = make_line_source(a.line, loop=True, seed=a.seed, faults=a.faults)
    ctx.load_recipe(recipe_name)
    truth = Counter()

    def on_unit(r):
        gt = None
        print(
            f"[SIMULATED] part={r.context.part_id:>4} serial={r.context.serial_number} -> {r.verdict.value:6} "
            f"{r.total_ms:6.1f} ms defects={len(r.defects)} {'; '.join(r.reasons[:2])}"
        )
        truth[r.verdict.value] += 1
        return gt

    runner = LineRunner(ctx, source, cycle_time_s=a.cycle, on_unit=on_unit)
    runner.start()
    t0 = time.time()
    try:
        while runner.units < a.units and time.time() - t0 < a.timeout:
            time.sleep(0.2)
    finally:
        stats = runner.stats()
        runner.stop()
        ctx.close()
    print(
        json.dumps(
            {"verdicts": dict(truth), **{k: stats[k] for k in ("units", "plc", "station", "service")}},
            indent=1,
            default=str,
        )
    )
    return 0 if runner.units >= a.units else 1


def cmd_inspect(a: argparse.Namespace, paths: list[Path] | None = None) -> int:
    from app.services.app_context import AppContext
    from core.models import Frame
    from vision.preprocessing.image_io import load_image

    ctx = AppContext(operator=a.operator)
    ctx.load_recipe(a.recipe)
    paths = paths or [Path(a.image)]
    counts = Counter()
    try:
        for i, p in enumerate(paths):
            try:
                img = load_image(p)
            except Exception as e:
                res = ctx.service.submit_acquisition_error(
                    ctx.make_context(fov_id=a.fov or p.stem), e
                ).result(30)
            else:
                fov = a.fov or p.stem.removesuffix("_test").removesuffix("_good")
                res = ctx.service.inspect_sync(
                    Frame(img, i, "cli", path=str(p)), ctx.make_context(fov_id=fov), 60
                )
            counts[res.verdict.value] += 1
            print(
                f"{p.name}: {res.verdict.value} {res.total_ms:.1f} ms defects={len(res.defects)} {res.reasons[:3]}"
            )
    finally:
        ctx.close()
    if len(paths) > 1:
        print(dict(counts))
    return 0


def cmd_batch(a: argparse.Namespace) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in exts)
    return cmd_inspect(a, paths)


def cmd_report(a: argparse.Namespace) -> int:
    from app.services.app_context import AppContext
    from database.export import export_csv, export_excel
    from database.repository import HistoryFilter

    ctx = AppContext()
    f = HistoryFilter()
    rows = ctx.repository.query(f, limit=100000, offset=0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        export_csv(rows, out)
    else:
        export_excel(rows, ctx.kpi.summary(f), ctx.kpi.pareto(f), out)
    print(f"{len(rows)} rows -> {out}")
    ctx.close()
    return 0


def cmd_gui(a: argparse.Namespace) -> int:
    from app.gui.main import main as gui_main

    return gui_main()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="smartaoi", description="SmartAOI industrial vision inspection (prototype)"
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--operator", default="operator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gui")
    d = sub.add_parser("demo", help="headless SIMULATED line: PLC simulator + dataset camera")
    d.add_argument("--line", choices=sorted(LINES), default="deeppcb")
    d.add_argument("--units", type=int, default=20)
    d.add_argument("--cycle", type=float, default=0.8)
    d.add_argument("--faults", type=float, default=0.0, help="probability of injected camera faults")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--timeout", type=float, default=600)
    i = sub.add_parser("inspect")
    i.add_argument("image")
    i.add_argument("--recipe", default=None)
    i.add_argument("--fov", default=None)
    b = sub.add_parser("batch")
    b.add_argument("folder")
    b.add_argument("--recipe", default=None)
    b.add_argument("--fov", default=None)
    r = sub.add_parser("report")
    r.add_argument("--out", default="reports/history.xlsx")
    a = ap.parse_args(argv)
    _setup_logging(a.verbose)
    return {
        "gui": cmd_gui,
        "demo": cmd_demo,
        "inspect": cmd_inspect,
        "batch": cmd_batch,
        "report": cmd_report,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
