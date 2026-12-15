"""Colours, fonts and the style sheet of the desktop interface (dark and light)."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory


@dataclass(frozen=True)
class Colors:
    name: str
    bg: str
    surface: str
    surface2: str
    border: str
    text: str
    muted: str
    accent: str
    on_accent: str
    accent_soft: str
    nav: str
    nav_text: str
    nav_active: str
    ok: str
    warn: str
    danger: str
    viewer_bg: str


DARK = Colors(
    name="dark", bg="#0f1718", surface="#152022", surface2="#1b292b", border="#263638", text="#e4ece9",
    muted="#8fa5a0", accent="#7fd1ae", on_accent="#0b2b2c", accent_soft="#1f3d38", nav="#0b1213",
    nav_text="#8fa5a0", nav_active="#7fd1ae", ok="#7fd1ae", warn="#f2b84b", danger="#ec7a6f", viewer_bg="#0b1112",
)
LIGHT = Colors(
    name="light", bg="#f3f6f5", surface="#ffffff", surface2="#eef3f1", border="#d9e2df", text="#132624",
    muted="#5d706c", accent="#13806f", on_accent="#ffffff", accent_soft="#dcefe9", nav="#0f3d3e",
    nav_text="#a9c9c1", nav_active="#ffffff", ok="#13806f", warn="#b9791a", danger="#c4473b", viewer_bg="#1a2426",
)

_current: Colors = DARK


def colors() -> Colors:
    return _current


def font(size: float = 10.0, weight: QFont.Weight = QFont.Normal) -> QFont:
    f = QFont()
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Noto Sans",
                   "DejaVu Sans"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    return f


def mono_font(size: float = 9.0) -> QFont:
    f = QFont()
    f.setFamilies(["Cascadia Mono", "Consolas", "JetBrains Mono", "SF Mono", "DejaVu Sans Mono", "monospace"])
    f.setStyleHint(QFont.Monospace)
    f.setPointSizeF(size)
    return f


def style_sheet(c: Colors) -> str:
    from topolux.gui.icons import svg_file

    check = svg_file("check", c.on_accent)
    return f"""
QWidget {{ color: {c.text}; }}
QMainWindow, QDialog, #page, QStackedWidget > QWidget#page {{ background: {c.bg}; }}
QToolTip {{ background: {c.surface2}; color: {c.text}; border: 1px solid {c.border}; padding: 6px;
    border-radius: 6px; }}
QLabel {{ background: transparent; }}
QLabel[role="display"] {{ font-size: 22pt; font-weight: 600; }}
QLabel[role="title"] {{ font-size: 15pt; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 11.5pt; font-weight: 600; }}
QLabel[role="muted"] {{ color: {c.muted}; }}
QLabel[role="caption"] {{ color: {c.muted}; font-size: 8.5pt; letter-spacing: 0.5px; }}
QLabel[role="value"] {{ font-size: 17pt; font-weight: 600; }}
QLabel[role="ok"] {{ color: {c.ok}; }}
QLabel[role="warn"] {{ color: {c.warn}; }}
QLabel[role="error"] {{ color: {c.danger}; }}
QLabel[role="chip"] {{ background: {c.accent_soft}; color: {c.accent}; border-radius: 9px; padding: 2px 9px;
    font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-warn"] {{ background: transparent; color: {c.warn}; border: 1px solid {c.warn}; border-radius: 9px;
    padding: 1px 8px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-error"] {{ background: transparent; color: {c.danger}; border: 1px solid {c.danger};
    border-radius: 9px; padding: 1px 8px; font-size: 8.5pt; font-weight: 600; }}
QLabel[role="chip-muted"] {{ background: {c.surface2}; color: {c.muted}; border-radius: 9px; padding: 2px 9px;
    font-size: 8.5pt; }}
QLabel[role="hint"] {{ background: {c.accent_soft}; color: {c.text}; border-radius: 8px; padding: 7px 12px;
    font-weight: 600; }}
QFrame[card="true"] {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 12px; }}
QFrame[card="flat"] {{ background: {c.surface2}; border: none; border-radius: 10px; }}
QFrame[card="drop"] {{ background: {c.surface}; border: 2px dashed {c.border}; border-radius: 16px; }}
QFrame[card="drop"][hover="true"] {{ border-color: {c.accent}; background: {c.accent_soft}; }}
QFrame[card="tile"] {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 14px; }}
QFrame[card="tile"]:hover {{ border-color: {c.accent}; background: {c.surface2}; }}
QFrame[card="tile-primary"] {{ background: {c.accent}; border: none; border-radius: 14px; }}
QFrame[card="tile-primary"]:hover {{ background: {QColor(c.accent).lighter(108).name()}; }}
QLabel[on="accent"] {{ color: {c.on_accent}; }}
QFrame[card="row"] {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 12px; }}
QFrame[card="row"]:hover {{ border-color: {c.accent}; }}
QLabel[role="thumb"] {{ background: {c.surface2}; border-radius: 8px; }}
QLabel[role="kbd"] {{ background: {c.surface2}; color: {c.muted}; border: 1px solid {c.border}; border-radius: 4px;
    padding: 0 5px; font-size: 8.5pt; }}
QFrame#header {{ background: {c.bg}; border-bottom: 1px solid {c.border}; }}
QFrame#nav {{ background: {c.nav}; }}
QFrame[sep="true"] {{ background: {c.border}; max-height: 1px; min-height: 1px; border: none; }}
QToolButton[nav="true"] {{ color: {c.nav_text}; background: transparent; border: none; border-radius: 10px;
    padding: 8px 2px 6px 2px; font-size: 8.5pt; }}
QToolButton[nav="true"]:hover {{ background: rgba(255,255,255,0.06); color: {c.nav_active}; }}
QToolButton[nav="true"]:checked {{ background: rgba(127,209,174,0.16); color: {c.nav_active}; font-weight: 600; }}
QToolButton[nav="true"]:disabled {{ color: rgba(160,180,175,0.35); }}
QPushButton {{ background: {c.surface2}; border: 1px solid {c.border}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ border-color: {c.accent}; }}
QPushButton:pressed {{ background: {c.accent_soft}; }}
QPushButton:disabled {{ color: {c.muted}; background: {c.surface}; border-color: {c.surface2}; }}
QPushButton[kind="primary"] {{ background: {c.accent}; color: {c.on_accent}; border: none; font-weight: 600;
    padding: 8px 18px; }}
QPushButton[kind="primary"]:hover {{ background: {QColor(c.accent).lighter(110).name()}; }}
QPushButton[kind="primary"]:disabled {{ background: {c.surface2}; color: {c.muted}; }}
QPushButton[kind="danger"] {{ background: transparent; color: {c.danger}; border: 1px solid {c.danger}; }}
QPushButton[kind="danger"]:hover {{ background: {c.danger}; color: {c.bg}; }}
QPushButton[kind="flat"], QToolButton[kind="flat"] {{ background: transparent; border: none; color: {c.muted};
    padding: 5px 8px; border-radius: 6px; }}
QPushButton[kind="flat"]:hover, QToolButton[kind="flat"]:hover {{ color: {c.text}; background: {c.surface2}; }}
QPushButton[kind="link"] {{ background: transparent; border: none; color: {c.accent}; padding: 2px 0;
    text-align: left; }}
QPushButton[kind="link"]:hover {{ text-decoration: underline; }}
QPushButton[kind="segment"] {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 10px;
    padding: 12px 14px; text-align: left; }}
QPushButton[kind="segment"]:checked {{ border: 2px solid {c.accent}; background: {c.accent_soft}; }}
QPushButton[kind="tile"] {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 14px;
    padding: 16px; text-align: left; font-size: 11pt; font-weight: 600; }}
QPushButton[kind="tile"]:hover {{ border-color: {c.accent}; background: {c.surface2}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextBrowser {{ background: {c.surface};
    border: 1px solid {c.border}; border-radius: 7px; padding: 5px 8px; selection-background-color: {c.accent};
    selection-color: {c.on_accent}; }}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {c.accent}; }}
QLineEdit[error="true"] {{ border-color: {c.danger}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c.surface}; border: 1px solid {c.border}; selection-background-color:
    {c.accent_soft}; selection-color: {c.text}; padding: 4px; outline: none; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; background: {c.surface};
    border: 1px solid {c.border}; }}
QCheckBox::indicator:hover {{ border-color: {c.accent}; }}
QCheckBox::indicator:checked {{ background: {c.accent}; border-color: {c.accent}; image: url({check}); }}
QProgressBar {{ background: {c.surface2}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {c.accent}; border-radius: 4px; }}
QProgressBar[thin="true"] {{ max-height: 4px; min-height: 4px; border-radius: 2px; }}
QProgressBar[thin="true"]::chunk {{ border-radius: 2px; }}
QProgressBar[state="failed"]::chunk {{ background: {c.danger}; }}
QProgressBar[state="cancelled"]::chunk {{ background: {c.warn}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c.border}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {c.muted}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {c.border}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QListWidget, QTreeWidget, QTableWidget {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 10px;
    padding: 4px; outline: none; alternate-background-color: {c.surface2}; }}
QListWidget::item, QTreeWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:hover, QTreeWidget::item:hover {{ background: {c.surface2}; }}
QListWidget::item:selected, QTreeWidget::item:selected {{ background: {c.accent_soft}; color: {c.text}; }}
QListWidget[kind="sections"] {{ background: transparent; border: none; }}
QHeaderView::section {{ background: {c.surface}; color: {c.muted}; border: none; border-bottom: 1px solid {c.border};
    padding: 6px; font-weight: 600; }}
QTableWidget {{ gridline-color: {c.border}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {c.muted}; padding: 8px 14px; border: none;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c.text}; border-bottom: 2px solid {c.accent}; }}
QSplitter::handle {{ background: {c.border}; }}
QSlider::groove:horizontal {{ height: 4px; background: {c.surface2}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c.accent}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}
QStatusBar {{ background: {c.bg}; color: {c.muted}; border-top: 1px solid {c.border}; }}
QMenu {{ background: {c.surface}; border: 1px solid {c.border}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: {c.accent_soft}; }}
QMessageBox, QProgressDialog {{ background: {c.surface}; }}
"""


def apply(app: QApplication, name: str = "dark") -> Colors:
    """Set the style, palette and style sheet of ``app``; ``name`` is dark, light or auto."""
    global _current
    if name == "auto":
        name = "dark" if _system_dark(app) else "light"
    _current = LIGHT if name == "light" else DARK
    c = _current
    app.setStyle(QStyleFactory.create("Fusion"))
    pal = QPalette()
    for role, col in ((QPalette.Window, c.bg), (QPalette.WindowText, c.text), (QPalette.Base, c.surface),
                      (QPalette.AlternateBase, c.surface2), (QPalette.Text, c.text), (QPalette.Button, c.surface2),
                      (QPalette.ButtonText, c.text), (QPalette.Highlight, c.accent),
                      (QPalette.HighlightedText, c.on_accent), (QPalette.ToolTipBase, c.surface2),
                      (QPalette.ToolTipText, c.text), (QPalette.PlaceholderText, c.muted), (QPalette.Link, c.accent)):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(c.muted))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(c.muted))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(c.muted))
    app.setPalette(pal)
    app.setFont(font(10))
    app.setStyleSheet(style_sheet(c) + _arrow_rule(c.muted))
    return c


def _system_dark(app: QApplication) -> bool:
    try:
        from PySide6.QtCore import Qt

        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return app.palette().color(QPalette.Window).lightness() < 128


def repolish(widget) -> None:
    """Apply style sheet rules after a dynamic property changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def _arrow_rule(color: str) -> str:
    """A chevron on every drop-down list, drawn from an SVG written to the temp folder."""
    import tempfile
    from pathlib import Path

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>')
    p = Path(tempfile.gettempdir()) / f"topolux-arrow-{color.lstrip('#')}.svg"
    try:
        if not p.exists():
            p.write_text(svg, encoding="utf-8")
    except OSError:
        return ""
    return f"\nQComboBox::down-arrow {{ image: url(\"{p.as_posix()}\"); width: 12px; height: 12px; }}\n"
