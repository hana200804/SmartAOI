"""HMI color scheme. Status colors follow common machine-vision HMI conventions."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

VERDICT_HEX = {"PASS": "#2e9e44", "FAIL": "#d43c3c", "REVIEW": "#f0a020"}
STATE_HEX = {"ok": "#2e9e44", "warn": "#f0a020", "error": "#d43c3c", "off": "#7a7f87"}

_DARK = """
QWidget { background:#1e2227; color:#e6e8eb; font-size:13px; }
QFrame#sidebar { background:#16191d; }
QPushButton { background:#2b3139; border:1px solid #3a424c; border-radius:4px; padding:6px 12px; }
QPushButton:hover { background:#343c46; }
QPushButton:checked { background:#2f6fb5; border-color:#3d86d6; }
QPushButton:disabled { color:#6b7280; }
QPushButton#nav { text-align:left; border:none; border-radius:0; padding:10px 14px; background:transparent; }
QPushButton#nav:checked { background:#2b3139; border-left:3px solid #3d86d6; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit, QPlainTextEdit, QTextEdit {
  background:#262b31; border:1px solid #3a424c; border-radius:3px; padding:4px; }
QTableView, QTableWidget { background:#22262b; alternate-background-color:#262b31; gridline-color:#343a41; }
QHeaderView::section { background:#2b3139; padding:4px; border:none; border-right:1px solid #3a424c; }
QGroupBox { border:1px solid #3a424c; border-radius:4px; margin-top:12px; padding-top:6px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; color:#9aa4b1; }
QLabel#kpiValue { font-size:26px; font-weight:600; }
QLabel#kpiTitle { color:#9aa4b1; }
QLabel#simBadge { background:#f0a020; color:#1e2227; font-weight:700; padding:2px 8px; border-radius:3px; }
"""

_LIGHT = """
QWidget { background:#f4f5f7; color:#1f2328; font-size:13px; }
QFrame#sidebar { background:#e4e7eb; }
QPushButton { background:#ffffff; border:1px solid #c7ccd3; border-radius:4px; padding:6px 12px; }
QPushButton:hover { background:#eef1f4; }
QPushButton:checked { background:#2f6fb5; color:white; border-color:#2f6fb5; }
QPushButton#nav { text-align:left; border:none; border-radius:0; padding:10px 14px; background:transparent; }
QPushButton#nav:checked { background:#ffffff; border-left:3px solid #2f6fb5; color:#1f2328; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit, QPlainTextEdit, QTextEdit {
  background:white; border:1px solid #c7ccd3; border-radius:3px; padding:4px; }
QTableView, QTableWidget { background:white; alternate-background-color:#f6f8fa; gridline-color:#dde1e6; }
QHeaderView::section { background:#e9ecef; padding:4px; border:none; border-right:1px solid #d0d5db; }
QGroupBox { border:1px solid #c7ccd3; border-radius:4px; margin-top:12px; padding-top:6px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; color:#57606a; }
QLabel#kpiValue { font-size:26px; font-weight:600; }
QLabel#kpiTitle { color:#57606a; }
QLabel#simBadge { background:#f0a020; color:#1f2328; font-weight:700; padding:2px 8px; border-radius:3px; }
"""


def apply_theme(app: QApplication, theme: str) -> None:
    app.setStyleSheet(_DARK if theme == "dark" else _LIGHT)
    try:
        import pyqtgraph as pg

        pg.setConfigOptions(
            background="#1e2227" if theme == "dark" else "w",
            foreground="#e6e8eb" if theme == "dark" else "#1f2328",
            antialias=True,
        )
    except Exception:
        pass
