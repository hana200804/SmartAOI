"""nav.analytics page (stub — to be implemented by the GUI worker)."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout

from app.gui.i18n import tr
from app.gui.pages.base import BasePage


class AnalyticsPage(BasePage):
    nav_key = "nav.analytics"

    def __init__(self, ctx, bridge, parent=None):
        super().__init__(ctx, bridge, parent)
        self._label = QLabel()
        QVBoxLayout(self).addWidget(self._label)
        self.retranslate()

    def retranslate(self) -> None:
        self._label.setText(tr(self.nav_key) + " — TODO")
