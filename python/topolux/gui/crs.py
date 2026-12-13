"""Coordinate system picker: suggestions for the area and the whole EPSG list, searchable."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import scan, theme
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import Card, button, label

KINDS = (
    ("all", "All"),
    ("projected", "Projected"),
    ("geographic", "Geographic"),
    ("compound", "With heights"),
)
_KIND_TEXT = {"projected": "Projected", "geographic": "Geographic", "geographic3d": "Geographic 3D",
              "compound": "With heights"}
MORE = "__more__"


@dataclass(frozen=True)
class CrsEntry:
    code: str  # "EPSG:5254"
    name: str
    kind: str  # projected, geographic, geographic3d or compound
    area: str
    bounds: tuple[float, float, float, float] | None  # west, south, east, north in degrees
    method: str = ""

    @property
    def text(self) -> str:
        return f"{self.code} {self.name} {self.area} {self.method}".casefold()


@lru_cache(maxsize=1)
def database() -> tuple[CrsEntry, ...]:
    """Every valid EPSG coordinate system that is projected, geographic or compound; empty without pyproj."""
    try:
        from pyproj.database import PJType, query_crs_info
    except ImportError:
        return ()
    kinds = {PJType.PROJECTED_CRS: "projected", PJType.GEOGRAPHIC_2D_CRS: "geographic",
             PJType.GEOGRAPHIC_3D_CRS: "geographic3d", PJType.COMPOUND_CRS: "compound"}
    out = []
    for i in query_crs_info(auth_name="EPSG", pj_types=list(kinds), allow_deprecated=False):
        a = i.area_of_use
        out.append(CrsEntry(f"EPSG:{i.code}", i.name, kinds[i.type], a.name if a else "",
                            (a.west, a.south, a.east, a.north) if a else None, i.projection_method_name or ""))
    return tuple(out)


@lru_cache(maxsize=1)
def _by_code() -> dict[str, CrsEntry]:
    return {e.code: e for e in database()}


def entry(code: str | None) -> CrsEntry | None:
    return _by_code().get(scan.normalise_crs(code).upper()) if code else None


def covers(e: CrsEntry, lat: float, lon: float) -> bool:
    if e.bounds is None:
        return False
    w, s, east, n = e.bounds
    if not s <= lat <= n:
        return False
    return w <= lon <= east if w <= east else (lon >= w or lon <= east)  # areas across the antimeridian


def _fold(text: str) -> str:
    return text.casefold().replace("ı", "i").replace("i̇", "i")


def search(text: str = "", kind: str = "all", lat: float | None = None, lon: float | None = None,
           here_only: bool = False) -> list[CrsEntry]:
    """Systems whose code, name, area or method holds every word of ``text``."""
    words = [_fold(w) for w in re.split(r"[\s,;/]+", text.strip()) if w]
    words = [w[5:] if w.startswith("epsg:") else w for w in words]
    out = []
    for e in database():
        if kind != "all" and not (e.kind == kind or (kind == "geographic" and e.kind == "geographic3d")):
            continue
        if here_only and lat is not None and lon is not None and not covers(e, lat, lon):
            continue
        t = _fold(e.text)
        if all(w in t for w in words):
            out.append(e)
    if words and words[0].isdigit():  # a code first when the search is a number
        out.sort(key=lambda e: e.code != f"EPSG:{words[0]}")
    return out


def regional(lat: float | None, lon: float | None) -> list[str]:
    """Usual systems for the area: the suggestions, then the national and UTM systems around it."""
    from topolux.georef.crs import utm_epsg

    codes = [c for c, _ in scan.suggest_crs(lat, lon) if c]
    if lat is None or lon is None:
        return [*codes, "EPSG:4326", "EPSG:4979"]
    zone = utm_epsg(lat, lon) % 100
    north = lat >= 0
    zones = [z for z in (zone - 1, zone, zone + 1) if 1 <= z <= 60]
    if 35.5 <= lat <= 42.5 and 25.5 <= lon <= 45.0:  # Türkiye
        codes += [f"EPSG:{c}" for c in range(5253, 5260)]  # TUREF / TM27..TM45 (3 degree)
        codes += [f"EPSG:{c}" for c in range(5269, 5276)]  # TUREF / 3-degree Gauss-Kruger
        codes += [f"EPSG:{c}" for c in range(2319, 2326)]  # ED50 / TM27..TM45
        codes += [f"EPSG:{32600 + z}" for z in range(35, 39)]  # WGS 84 / UTM 35N..38N
        codes += [f"EPSG:{23000 + z}" for z in range(35, 39)]  # ED50 / UTM 35N..38N
        codes += ["EPSG:5252", "EPSG:5251"]  # TUREF geographic
    codes += [f"EPSG:{(32600 if north else 32700) + z}" for z in zones]
    if north and 34 <= lat <= 72 and -16 <= lon <= 45:
        codes += [f"EPSG:{25800 + z}" for z in zones if 28 <= z <= 38]  # ETRS89 / UTM
        codes += ["EPSG:3035", "EPSG:4258"]
    codes += ["EPSG:4326", "EPSG:4979"]
    seen: list[str] = []
    for c in codes:
        if c not in seen and (not database() or c in _by_code()):
            seen.append(c)
    return seen


def describe(code: str | None) -> str:
    """"Name (EPSG:x)" for the picker."""
    if not code:
        return tr("Automatic (UTM zone of the area)")
    e = entry(code)
    name = e.name if e else scan.crs_name(code)
    if name and name != code:
        return f"{name} ({code})"
    return code if len(code) < 60 else code[:57] + "…"


@lru_cache(maxsize=1)
def world_outlines():
    """Coastlines and land borders (Natural Earth 1:50m) as lists of (n, 2) lon/lat arrays."""
    path = Path(__file__).with_name("assets") / "world_outlines.npz"
    if not path.exists():
        return [], []
    data = np.load(path)

    def unpack(deltas, counts):
        lines, i = [], 0
        for n in counts:
            a = np.cumsum(deltas[i : i + n].astype(np.int32), axis=0) / 100.0
            lines.append((a, a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()))
            i += n
        return lines

    return unpack(data["coast"], data["coast_n"]), unpack(data["border"], data["border_n"])


class AreaMap(QWidget):
    """World map (coastlines and borders) with the area of use of a system and the photo location."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bounds = None
        self.point = None
        self.setMinimumHeight(190)

    def set(self, bounds, point):
        self.bounds, self.point = bounds, point
        self.update()

    def paintEvent(self, _):  # noqa: N802
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        w = min(r.width(), r.height() * 2)
        box = QRectF(r.center().x() - w / 2, r.top(), w, min(w / 2, r.height() - 22))
        # the view zooms to the area when it is small
        x0, y0, x1, y1 = -180.0, -90.0, 180.0, 90.0
        if self.bounds:
            west, s, east, n = self.bounds
            if east < west:
                east += 360
            aspect = box.width() / max(box.height(), 1)
            span = max(east - west, (n - s) * aspect, 8.0) * 1.6
            cx, cy = (west + east) / 2, (s + n) / 2
            x0, x1 = cx - span / 2, cx + span / 2
            y0, y1 = cy - span / aspect / 2, cy + span / aspect / 2

        def pt(lon, lat):
            return (box.left() + (lon - x0) / (x1 - x0) * box.width(),
                    box.bottom() - (lat - y0) / (y1 - y0) * box.height())

        p.fillRect(box, QColor(c.surface2))
        p.setClipRect(box)
        step = 30 if x1 - x0 > 120 else 10 if x1 - x0 > 40 else 5 if x1 - x0 > 15 else 1
        p.setPen(QPen(QColor(c.border), 1))
        lon = (int(x0) // step) * step
        while lon <= x1:
            a, _ = pt(lon, 0)
            p.drawLine(int(a), int(box.top()), int(a), int(box.bottom()))
            lon += step
        lat = (int(y0) // step) * step
        while lat <= y1:
            _, b = pt(0, lat)
            p.drawLine(int(box.left()), int(b), int(box.right()), int(b))
            lat += step
        coast, border = world_outlines()
        sx = box.width() / (x1 - x0)
        sy = box.height() / (y1 - y0)
        for lines, alpha, width in ((border, 110, 0.8), (coast, 230, 1.1)):
            col = QColor(c.muted)
            col.setAlpha(alpha)
            pen = QPen(col, width)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            for shift in (-360.0, 0.0, 360.0):  # views that cross the antimeridian
                if x1 < -180 + shift or x0 > 180 + shift:
                    continue
                for a, lo0, lo1, la0, la1 in lines:
                    if lo1 + shift < x0 or lo0 + shift > x1 or la1 < y0 or la0 > y1:
                        continue
                    xs = box.left() + (a[:, 0] + shift - x0) * sx
                    ys = box.bottom() - (a[:, 1] - y0) * sy
                    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in zip(xs, ys)]))
        if self.bounds:
            west, s, east, n = self.bounds
            if east < west:
                east += 360
            ax, ay = pt(west, n)
            bx, by = pt(east, s)
            acc = QColor(c.accent)
            fill = QColor(acc)
            fill.setAlpha(60)
            p.setPen(QPen(acc, 2))
            p.setBrush(fill)
            p.drawRect(QRectF(ax, ay, max(bx - ax, 2), max(by - ay, 2)))
        if self.point:
            lat, lon = self.point
            x, y = pt(lon, lat)
            p.setPen(QPen(QColor(c.bg), 2))
            p.setBrush(QColor(c.warn))
            p.drawEllipse(QRectF(x - 5, y - 5, 10, 10))
        p.setClipping(False)
        f = p.font()
        f.setPointSizeF(f.pointSizeF() * 0.8)
        p.setFont(f)
        p.setPen(QColor(c.muted))
        lon = (int(x0) // step + 1) * step
        while lon < x1:
            a, _ = pt(lon, 0)
            if box.left() + 12 < a < box.right() - 12:
                p.drawText(QRectF(a - 30, box.bottom() + 2, 60, 14), Qt.AlignHCenter | Qt.AlignTop,
                           f"{abs(lon)}°{'E' if lon > 0 else 'W' if lon < 0 else ''}")
            lon += step
        p.setPen(QPen(QColor(c.border), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(box, 6, 6)
        p.end()


class _RowDelegate(QStyledItemDelegate):
    """Two lines per system: the name, and the code, kind and area in a quieter colour."""

    def sizeHint(self, option, index):  # noqa: N802
        if not index.flags() & Qt.ItemIsSelectable:
            return QSize(option.rect.width(), 30)
        return QSize(option.rect.width(), 50 if index.data(Qt.UserRole + 2) else 36)

    def paint(self, p, option, index):
        c = theme.colors()
        r = option.rect
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if not index.flags() & Qt.ItemIsSelectable:
            f = p.font()
            f.setPointSizeF(f.pointSizeF() * 0.82)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(c.muted))
            p.drawText(r.adjusted(12, 8, -8, 0), Qt.AlignLeft | Qt.AlignVCenter, index.data(Qt.DisplayRole))
            p.restore()
            return
        if option.state & QStyle.State_Selected:
            p.setBrush(QColor(c.accent_soft))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(r).adjusted(3, 1, -3, -1), 7, 7)
        elif option.state & QStyle.State_MouseOver:
            p.setBrush(QColor(c.surface2))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(r).adjusted(3, 1, -3, -1), 7, 7)
        name = index.data(Qt.DisplayRole)
        sub = index.data(Qt.UserRole + 2) or ""
        x, w = r.left() + 12, r.width() - 24
        f = p.font()
        f.setWeight(f.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(c.text))
        top = r.top() + (7 if sub else 0)
        h = 20 if sub else r.height()
        p.drawText(QRectF(x, top, w, h), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(f).elidedText(name, Qt.ElideRight, int(w)))
        if sub:
            f2 = option.font
            f2.setPointSizeF(f2.pointSizeF() * 0.88)
            p.setFont(f2)
            p.setPen(QColor(c.muted))
            p.drawText(QRectF(x, top + 20, w, 18), Qt.AlignLeft | Qt.AlignVCenter,
                       QFontMetrics(f2).elidedText(sub, Qt.ElideRight, int(w)))
        p.restore()


class CrsDialog(QDialog):
    """Search the coordinate systems; suggestions for the photo location come first."""

    def __init__(self, parent=None, current: str | None = None, lat: float | None = None,
                 lon: float | None = None, title: str | None = None, allow_none: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(title or tr("Coordinate system"))
        self.resize(980, 620)
        self.lat, self.lon = lat, lon
        self.allow_none = allow_none
        self.code: str | None = current
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)
        lay.addWidget(label(title or tr("Coordinate system"), "title"))

        top = QHBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText(tr("Search by name, EPSG code or country, e.g. TUREF 30, 5254, Türkiye"))
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(lambda _: self._timer.start())
        top.addWidget(self.search_box, 1)
        self.kind_btns = {}
        for k, t in KINDS:
            b = QPushButton(tr(t))
            b.setCheckable(True)
            b.setProperty("kind", "segment")
            b.setChecked(k == "all")
            b.clicked.connect(lambda _=False, kk=k: self._kind(kk))
            self.kind_btns[k] = b
            top.addWidget(b)
        lay.addLayout(top)
        self.here = QCheckBox(tr("Only systems used at the photo location"))
        self.here.setChecked(lat is not None)
        self.here.setVisible(lat is not None)
        self.here.toggled.connect(lambda _: self._refresh())
        lay.addWidget(self.here)

        body = QHBoxLayout()
        body.setSpacing(14)
        self.list = QListWidget()
        self.list.setItemDelegate(_RowDelegate(self.list))
        self.list.setMouseTracking(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._current)
        self.list.itemDoubleClicked.connect(lambda it: self.accept() if it.data(Qt.UserRole) is not None
                                            or self._is_none(it) else None)
        body.addWidget(self.list, 3)
        side = Card()
        self.d_name = label("", "h2", wrap=True)
        self.d_code = label("", "muted")
        self.d_area = label("", None, wrap=True)
        self.d_method = label("", "muted", wrap=True)
        self.d_note = label("", "warn", wrap=True)
        self.map = AreaMap()
        for w in (self.d_name, self.d_code, self.map, self.d_area, self.d_method, self.d_note):
            side.add(w)
        side.add(QWidget(), 1)
        custom = Card(tr("Other system (WKT or PROJ text)"))
        row = QHBoxLayout()
        self.custom = QLineEdit()
        self.custom.setPlaceholderText("+proj=tmerc +lat_0=0 +lon_0=30 +k=1 +x_0=500000 …")
        row.addWidget(self.custom, 1)
        row.addWidget(button(tr("Use this"), None, None, self._use_custom))
        custom.add(row)
        self.custom_msg = label("", "muted", wrap=True)
        custom.add(self.custom_msg)
        right = QVBoxLayout()
        right.addWidget(side, 1)
        right.addWidget(custom)
        body.addLayout(right, 2)
        lay.addLayout(body, 1)

        bottom = QHBoxLayout()
        self.count = label("", "muted")
        bottom.addWidget(self.count)
        bottom.addStretch(1)
        bottom.addWidget(button(tr("Cancel"), "flat", None, self.reject))
        self.ok = button(tr("Select"), "primary", None, self.accept)
        bottom.addWidget(self.ok)
        lay.addLayout(bottom)

        self._kind_value = "all"
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._refresh)
        if current and not entry(current):
            self.custom.setText(current)
        self._refresh(select=current)
        self.search_box.setFocus()

    # list
    def _kind(self, k):
        self._kind_value = k
        for kk, b in self.kind_btns.items():
            b.setChecked(kk == k)
        self._refresh()

    def _header(self, text):
        it = QListWidgetItem(text.upper())
        it.setFlags(Qt.NoItemFlags)
        self.list.addItem(it)

    def _row(self, code: str | None, e: CrsEntry | None):
        if e is not None:
            area = e.area.rstrip(".")
            text, sub = e.name, f"{e.code}  ·  {tr(_KIND_TEXT[e.kind])}  ·  {area}"
        else:
            text, sub = self.allow_none or tr("Automatic (UTM zone of the area)"), ""
        it = QListWidgetItem(text)
        it.setData(Qt.UserRole + 2, sub)
        it.setData(Qt.UserRole, code)
        it.setData(Qt.UserRole + 1, code is None)
        it.setToolTip(f"{text}\n{sub}" if sub else text)
        self.list.addItem(it)
        return it

    @staticmethod
    def _is_none(it):
        return bool(it.data(Qt.UserRole + 1))

    def _refresh(self, select: str | None = None):
        select = select if select is not None else self.code
        text = self.search_box.text()
        kind = self._kind_value
        here = self.here.isChecked()
        results = search(text, kind, self.lat, self.lon, here)
        self.list.blockSignals(True)
        self.list.clear()
        chosen = None
        sugg = [] if text.strip() else [entry(c) for c in regional(self.lat, self.lon)]
        sugg = [e for e in sugg if e and (kind == "all" or e.kind == kind
                                         or (kind == "geographic" and e.kind == "geographic3d"))]
        if sugg or (not text.strip() and self.allow_none is not None):
            self._header(tr("Suggested for this area") if self.lat is not None else tr("Common systems"))
            if not text.strip():
                it = self._row(None, None)
                if select is None:
                    chosen = it
            for e in sugg:
                it = self._row(e.code, e)
                if e.code == select and chosen is None:
                    chosen = it
            shown = {e.code for e in sugg}
            results = [e for e in results if e.code not in shown]
        limit = 2000
        if results:
            self._header(tr("All coordinate systems") if not text.strip() else tr("Search results"))
            for e in results[:limit]:
                it = self._row(e.code, e)
                if e.code == select and chosen is None:
                    chosen = it
        total = len(results) + len(sugg)
        self.count.setText(tr("{n} coordinate systems", n=number(total)) if total else
                           tr("No coordinate system matches the search.") if database() else
                           tr("The list needs pyproj: pip install pyproj"))
        self.list.blockSignals(False)
        if chosen is None:
            for i in range(self.list.count()):
                it = self.list.item(i)
                if it.flags() & Qt.ItemIsSelectable:
                    chosen = it
                    break
        if chosen is not None:
            self.list.setCurrentItem(chosen)
            self.list.scrollToItem(chosen)
        self._current(chosen, None)

    def _current(self, it, _prev):
        if it is None or not (it.flags() & Qt.ItemIsSelectable):
            self.ok.setEnabled(False)
            return
        self.ok.setEnabled(True)
        code = it.data(Qt.UserRole)
        self.code = code
        e = entry(code) if code else None
        point = (self.lat, self.lon) if self.lat is not None else None
        if e is None:
            self.d_name.setText(it.text())
            self.d_code.setText("")
            self.d_area.setText(tr("Topolux picks the UTM zone of the photo location.") if code is None else "")
            self.d_method.setText("")
            self.d_note.setText("")
            self.map.set(None, point)
            return
        self.d_name.setText(e.name)
        self.d_code.setText(f"{e.code}  ·  {tr(_KIND_TEXT[e.kind])}")
        self.d_area.setText(tr("Used in: {a}", a=e.area) if e.area else "")
        self.d_method.setText(e.method)
        notes = []
        if point and not covers(e, *point):
            notes.append(tr("The photos are outside the area of this system."))
        if e.kind == "compound":
            notes.append(tr("Heights in this system need its geoid model; PROJ downloads it when the network "
                            "is enabled (PROJ_NETWORK=ON)."))
        if e.kind.startswith("geographic"):
            notes.append(tr("Maps in degrees are hard to measure on; a projected system is usually better."))
        self.d_note.setText("\n".join(notes))
        self.map.set(e.bounds, point)

    def _use_custom(self):
        text = self.custom.text().strip()
        if not text:
            return
        try:
            from pyproj import CRS

            crs = CRS.from_user_input(scan.normalise_crs(text))
        except Exception as exc:  # noqa: BLE001 - pyproj raises CRSError
            self.custom_msg.setText(tr("Not a coordinate system: {e}", e=str(exc).splitlines()[0][:160]))
            return
        auth = crs.to_authority(min_confidence=90)
        self.code = f"{auth[0]}:{auth[1]}" if auth else scan.normalise_crs(text)
        self.custom_msg.setText(crs.name)
        super().accept()

    def accept(self):
        it = self.list.currentItem()
        if it is not None and it.flags() & Qt.ItemIsSelectable:
            self.code = it.data(Qt.UserRole)
        super().accept()


class CrsPicker(QComboBox):
    """The suggestions for the area in a list, and "More coordinate systems…" for the whole EPSG list."""

    picked = Signal(object)  # str | None

    def __init__(self, parent=None, none_text: str | None = None, title: str | None = None):
        super().__init__(parent)
        self.setMinimumWidth(320)
        self.none_text = none_text
        self.title = title
        self.lat = self.lon = None
        self._value: str | None = None
        self._last = 0
        self.activated.connect(self._activated)

    def fill(self, items, value: str | None, lat: float | None = None, lon: float | None = None):
        """``items`` are (code, text) pairs; ``None`` is the automatic or "same as" choice."""
        self.lat, self.lon = lat, lon
        self.blockSignals(True)
        self.clear()
        seen = set()
        for code, text in items:
            if code in seen:
                continue
            seen.add(code)
            self.addItem(self.none_text if code is None and self.none_text else text, code)
        if value is not None and value not in seen:
            self.insertItem(0, describe(value), value)
        if None not in seen and self.none_text:
            self.addItem(self.none_text, None)
        self.insertSeparator(self.count())
        self.addItem(tr("More coordinate systems…"), MORE)
        self._value = value
        self._last = max(self.findData(value), 0)
        self.setCurrentIndex(self._last)
        self.blockSignals(False)

    def value(self):
        return self._value

    def setValue(self, code: str | None):  # noqa: N802 - Qt style
        i = self.findData(code)
        if i < 0:
            self.insertItem(0, describe(code), code)
            i = 0
        self._last = i
        self.setCurrentIndex(i)
        self._set(code)

    def open_dialog(self):
        dlg = CrsDialog(self.window(), self._value, self.lat, self.lon, self.title, self.none_text)
        if dlg.exec() == QDialog.Accepted:
            self.setValue(dlg.code)
        else:
            self.setCurrentIndex(self._last)

    def _activated(self, i):
        code = self.itemData(i)
        if code == MORE:
            return self.open_dialog()
        self._last = i
        self._set(code)

    def _set(self, code):
        if code != self._value:
            self._value = code
            self.picked.emit(code)
