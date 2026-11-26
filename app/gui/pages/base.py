"""Base class every page derives from."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from app.gui.bridge import QtBridge
from app.services.app_context import AppContext


class BasePage(QWidget):
    """Pages receive the shared AppContext + QtBridge.

    * Build widgets in ``__init__``; call ``self.retranslate()`` at the end.
    * ``retranslate()`` sets every user-visible string via ``app.gui.i18n.tr``.
    * ``on_show()`` is called each time the page becomes visible (refresh data here,
      using background threads for anything that may take > 50 ms).
    """

    nav_key = "nav.overview"

    def __init__(self, ctx: AppContext, bridge: QtBridge, parent: QWidget | None = None):
        super().__init__(parent)
        self.ctx = ctx
        self.bridge = bridge

    def retranslate(self) -> None:  # override
        pass

    def on_show(self) -> None:  # override
        pass
