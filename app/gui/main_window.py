"""Main HMI window: sidebar navigation, page stack, global status strip."""

from __future__ import annotations

import importlib
import logging
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.gui import i18n
from app.gui.bridge import QtBridge
from app.gui.i18n import tr
from app.gui.theme import STATE_HEX, apply_theme
from app.services.app_context import AppContext

log = logging.getLogger(__name__)

# (nav key, module, class) — order = sidebar order
PAGES: list[tuple[str, str, str]] = [
    ("nav.overview", "app.gui.pages.overview", "OverviewPage"),
    ("nav.live", "app.gui.pages.live", "LivePage"),
    ("nav.batch", "app.gui.pages.batch", "BatchPage"),
    ("nav.history", "app.gui.pages.history", "HistoryPage"),
    ("nav.analytics", "app.gui.pages.analytics", "AnalyticsPage"),
    ("nav.recipes", "app.gui.pages.recipes", "RecipesPage"),
    ("nav.models", "app.gui.pages.models", "ModelsPage"),
    ("nav.camera", "app.gui.pages.camera", "CameraPage"),
    ("nav.plc", "app.gui.pages.plc", "PlcPage"),
    ("nav.logs", "app.gui.pages.logs", "LogsPage"),
    ("nav.settings", "app.gui.pages.settings", "SettingsPage"),
]


class StatusLamp(QLabel):
    def set_state(self, name: str, state: str, detail: str = "") -> None:
        color = STATE_HEX.get(state, STATE_HEX["off"])
        self.setText(f"<span style='color:{color}'>●</span> {name}")
        self.setToolTip(detail)


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext, bridge: QtBridge):
        super().__init__()
        self.ctx, self.bridge = ctx, bridge
        self.resize(1440, 900)
        root = QWidget()
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        side = QFrame(objectName="sidebar")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 8, 0, 8)
        self.brand = QLabel("<b>SmartAOI</b>")
        self.brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sl.addWidget(self.brand)
        self.nav = QButtonGroup(self)
        self.nav_buttons: list[QPushButton] = []
        self.stack = QStackedWidget()
        self.pages: list[QWidget] = []
        for i, (key, module, cls) in enumerate(PAGES):
            b = QPushButton(objectName="nav", checkable=True)
            b.setProperty("nav_key", key)
            self.nav.addButton(b, i)
            self.nav_buttons.append(b)
            sl.addWidget(b)
            page = self._make_page(module, cls)
            self.pages.append(page)
            self.stack.addWidget(page)
        sl.addStretch(1)
        self.lang = QComboBox()
        self.lang.addItems(["Tiếng Việt", "English"])
        self.lang.setCurrentIndex(0 if i18n.language() == "vi" else 1)
        self.lang.currentIndexChanged.connect(lambda idx: i18n.set_language("vi" if idx == 0 else "en"))
        self.theme_btn = QPushButton("☀ / ☾")
        self.theme_btn.clicked.connect(self._toggle_theme)
        sl.addWidget(self.lang)
        sl.addWidget(self.theme_btn)
        self.nav.idClicked.connect(self.show_page)

        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(8, 6, 8, 6)
        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet("font-size:16px; font-weight:600")
        self.sim_badge = QLabel(objectName="simBadge")
        self.lamp_camera, self.lamp_plc, self.lamp_model = StatusLamp(), StatusLamp(), StatusLamp()
        self.recipe_lbl = QLabel()
        top.addWidget(self.title)
        top.addStretch(1)
        for w in (self.recipe_lbl, self.lamp_camera, self.lamp_plc, self.lamp_model, self.sim_badge):
            top.addWidget(w)
        ml.addLayout(top)
        ml.addWidget(self.stack, 1)

        lay.addWidget(side)
        lay.addWidget(main, 1)
        self.setCentralWidget(root)

        i18n.on_language_changed(lambda _l: self.retranslate())
        bridge.stats_updated.connect(self._on_stats)
        self.retranslate()
        self.show_page(0)

    def _make_page(self, module: str, cls: str) -> QWidget:
        try:
            page_cls = getattr(importlib.import_module(module), cls)
            return page_cls(self.ctx, self.bridge)
        except Exception:
            log.exception("page %s.%s failed", module, cls)
            w = QPlainTextEdit()
            w.setReadOnly(True)
            w.setPlainText(f"{tr('common.page_failed')}: {module}.{cls}\n\n{traceback.format_exc()}")
            return w

    def show_page(self, idx: int) -> None:
        self.nav_buttons[idx].setChecked(True)
        self.stack.setCurrentIndex(idx)
        self.title.setText(tr(PAGES[idx][0]))
        page = self.pages[idx]
        if hasattr(page, "on_show"):
            try:
                page.on_show()
            except Exception:
                log.exception("on_show failed")

    def retranslate(self) -> None:
        self.setWindowTitle(tr("app.title"))
        # keep the sidebar selector in sync when the language is changed elsewhere (Settings page)
        want = 0 if i18n.language() == "vi" else 1
        if self.lang.currentIndex() != want:
            self.lang.blockSignals(True)
            self.lang.setCurrentIndex(want)
            self.lang.blockSignals(False)
        for b in self.nav_buttons:
            b.setText(tr(b.property("nav_key")))
        self.title.setText(tr(PAGES[self.stack.currentIndex()][0]))
        for p in self.pages:
            if hasattr(p, "retranslate"):
                try:
                    p.retranslate()
                except Exception:
                    log.exception("retranslate failed")
        self._on_stats(self.bridge.snapshot())

    def _toggle_theme(self) -> None:
        self.ctx.config.theme = "light" if self.ctx.config.theme == "dark" else "dark"
        apply_theme(QApplication.instance(), self.ctx.config.theme)

    def _on_stats(self, s: dict) -> None:
        sim = s.get("plc_mode") == "sim"
        self.sim_badge.setText(tr("app.simulated") if sim else "REAL")
        self.sim_badge.setVisible(True)
        self.recipe_lbl.setText(f"{tr('status.recipe')}: {s.get('recipe') or '—'}")
        line = s.get("line") or {}
        cam_state = line.get("camera_state")
        self.lamp_camera.set_state(
            tr("status.camera"),
            "ok" if cam_state == "OPEN" else ("warn" if cam_state else "off"),
            str(cam_state or "idle"),
        )
        st = line.get("station_state")
        plc_state = "off" if not st else ("ok" if st in ("READY", "BUSY", "IDLE") else "error")
        self.lamp_plc.set_state(tr("status.plc"), plc_state, str(st or "idle"))
        insp = s.get("inspectors") or []
        if not insp:
            self.lamp_model.set_state(tr("status.model"), "off", "no recipe")
        else:
            bad = [i["name"] for i in insp if not i["available"]]
            self.lamp_model.set_state(tr("status.model"), "error" if bad else "ok", ", ".join(bad) or "OK")
