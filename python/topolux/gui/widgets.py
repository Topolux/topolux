"""Small building blocks of the interface: cards, labels, switches, chips."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import icons, theme


def label(text: str = "", role: str | None = None, wrap: bool = False, selectable: bool = False) -> QLabel:
    w = QLabel(text)
    if role:
        w.setProperty("role", role)
    w.setWordWrap(wrap)
    if selectable:
        w.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return w


def set_role(w: QWidget, role: str) -> None:
    w.setProperty("role", role)
    theme.repolish(w)


def button(text: str, kind: str | None = None, icon: str | None = None, slot=None, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    if icon:
        c = theme.colors()
        col = c.on_accent if kind == "primary" else (c.danger if kind == "danger" else c.text)
        b.setIcon(icons.icon(icon, col, 18, disabled=c.muted))
        b.setIconSize(QSize(16, 16))
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


def hline() -> QFrame:
    f = QFrame()
    f.setProperty("sep", "true")
    return f


class Card(QFrame):
    """Rounded panel with an optional title row."""

    def __init__(self, title: str = "", subtitle: str = "", kind: str = "true", parent=None, margins=16):
        super().__init__(parent)
        self.setProperty("card", kind)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(margins, margins - 2, margins, margins)
        self.lay.setSpacing(8)
        self.header = None
        if title:
            self.header = QHBoxLayout()
            self.title = label(title, "h2")
            self.header.addWidget(self.title)
            self.header.addStretch(1)
            self.lay.addLayout(self.header)
        if subtitle:
            self.subtitle = label(subtitle, "muted", wrap=True)
            self.lay.addWidget(self.subtitle)

    def add(self, w, stretch: int = 0):
        if isinstance(w, QWidget):
            self.lay.addWidget(w, stretch)
        else:
            self.lay.addLayout(w, stretch)
        return w


class StatCard(Card):
    """A caption, a big value and a line under it, with an icon."""

    def __init__(self, caption: str, icon_name: str, parent=None):
        super().__init__(parent=parent, margins=14)
        top = QHBoxLayout()
        self.icon = QLabel()
        self.icon.setPixmap(icons.pixmap(icon_name, theme.colors().accent, 18))
        top.addWidget(self.icon)
        self.caption = label(caption.upper(), "caption")
        top.addWidget(self.caption, 1)
        self.lay.addLayout(top)
        self.value = label("–", "value")
        self.lay.addWidget(self.value)
        self.detail = label("", "muted", wrap=True)
        self.lay.addWidget(self.detail)
        self.lay.addStretch(1)
        self.setMinimumWidth(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def set(self, value: str, detail: str = "", state: str | None = None):
        self.value.setText(value)
        self.detail.setText(detail)
        set_role(self.detail, {"warn": "warn", "error": "error", "ok": "ok"}.get(state or "", "muted"))


class Switch(QAbstractButton):
    """A toggle switch with a text on its right."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def sizeHint(self):  # noqa: N802
        fm = self.fontMetrics()
        return QSize(44 + fm.horizontalAdvance(self.text()) + 4, max(24, fm.height() + 6))

    def paintEvent(self, _):  # noqa: N802
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = 18
        y = (self.height() - h) / 2
        track = QRectF(1, y, 34, h)
        on = self.isChecked()
        enabled = self.isEnabled()
        p.setPen(Qt.NoPen if on else QPen(QColor(c.border), 1))
        col = QColor(c.accent if on else c.surface2)
        if not enabled:
            col.setAlphaF(0.4)
        p.setBrush(col)
        p.drawRoundedRect(track, h / 2, h / 2)
        knob = QColor(c.on_accent if on else c.muted)
        p.setPen(Qt.NoPen)
        p.setBrush(knob)
        cx = track.right() - h / 2 if on else track.left() + h / 2
        p.drawEllipse(QPointF(cx, y + h / 2), 6.5, 6.5)
        p.setPen(QColor(c.text if enabled else c.muted))
        p.drawText(QRectF(44, 0, self.width() - 44, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        p.end()


class ChoiceButton(QPushButton):
    """Checkable tile with a title and a description (used for presets)."""

    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setProperty("kind", "segment")
        self.setCursor(Qt.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self.t = label(title, "h2")
        self.t.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.d = label(text, "muted", wrap=True)
        self.d.setAttribute(Qt.WA_TransparentForMouseEvents)
        lay.addWidget(self.t)
        lay.addWidget(self.d)
        self.setMinimumHeight(86)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def sizeHint(self):  # noqa: N802
        return self.layout().sizeHint() + QSize(0, 4)


class Chip(QLabel):
    def __init__(self, text: str = "", kind: str = "chip"):
        super().__init__(text)
        self.setProperty("role", kind)

    def set(self, text: str, kind: str = "chip"):
        self.setText(text)
        set_role(self, kind)


class Spinner(QWidget):
    """A small turning arc for work in progress."""

    def __init__(self, size: int = 18, parent=None):
        super().__init__(parent)
        from PySide6.QtCore import QTimer

        self.setFixedSize(size, size)
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)

    def start(self):
        self.timer.start()
        self.show()

    def stop(self):
        self.timer.stop()

    def _tick(self):
        self.angle = (self.angle + 24) % 360
        self.update()

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(theme.colors().accent), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        r = QRectF(2, 2, self.width() - 4, self.height() - 4)
        p.drawArc(r, -self.angle * 16, 270 * 16)
        p.end()


class ClickFrame(QFrame):
    clicked = Signal()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(ev)
