"""GUI entry point.

.venv/bin/python -m app.gui.main                 # run the HMI
.venv/bin/python -m app.gui.main --screenshots assets/screenshots   # capture every page (real app)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app.gui import i18n  # noqa: E402
from app.gui.bridge import QtBridge  # noqa: E402
from app.gui.main_window import PAGES, MainWindow  # noqa: E402
from app.gui.theme import apply_theme  # noqa: E402
from app.services.app_context import AppContext  # noqa: E402


def _capture(win: MainWindow, out: Path, app: QApplication, delay_ms: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx = {"i": 0}

    def step():
        i = idx["i"]
        if i >= len(PAGES):
            app.quit()
            return
        win.show_page(i)

        def grab():
            name = PAGES[i][0].split(".")[1]
            win.grab().save(str(out / f"{i + 1:02d}_{name}_{i18n.language()}.png"))
            idx["i"] += 1
            step()

        QTimer.singleShot(delay_ms, grab)

    step()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshots", type=Path, default=None)
    ap.add_argument("--shot-delay-ms", type=int, default=1500)
    ap.add_argument(
        "--start-line", choices=["deeppcb", "visa"], default=None, help="auto-start a simulated line"
    )
    ap.add_argument("--lang", choices=["vi", "en"], default=None)
    a = ap.parse_args(argv if argv is not None else sys.argv[1:] if __name__ == "__main__" else [])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = QApplication.instance() or QApplication(sys.argv)
    ctx = AppContext()
    i18n.set_language(a.lang or ctx.config.language)
    apply_theme(app, ctx.config.theme)
    bridge = QtBridge(ctx)
    win = MainWindow(ctx, bridge)
    win.show()
    if a.start_line:
        bridge.start_line(a.start_line)
    else:
        bridge.load_recipe_async()
    if a.screenshots:
        QTimer.singleShot(a.shot_delay_ms * 3, lambda: _capture(win, a.screenshots, app, a.shot_delay_ms))
    code = app.exec()
    bridge.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
