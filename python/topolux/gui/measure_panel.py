"""Measuring on the map: the tool panel, the results and the profile chart.

The map draws what you click (see :class:`topolux.gui.mapview.MapView`);
this panel turns each finished shape into a measurement on the DSM and DTM
through :meth:`topolux.Project.measure`, keeps it with the project and lists
the saved ones. Profiles and cross-sections show in a chart under the
figures.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import theme
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import button, hline, label

# tool key -> (button text, hint)
TOOLS = (
    ("point", "Point", "Click a point."),
    ("distance", "Distance", "Click along the line, double-click the last point."),
    ("area", "Area", "Click the corners, double-click the last one."),
    ("profile", "Profile", "Click along the line, double-click the last point."),
    ("sections", "Sections", "Click the axis, double-click its last point."),
    ("volume", "Volume", "Click the corners around the pile or pit, double-click the last one."),
)
KIND_TITLES = {"point": "Point", "distance": "Distance", "area": "Area", "profile": "Profile",
               "sections": "Cross-sections", "volume": "Volume"}
# result key -> (label, unit, decimals)
ROWS = {
    "x": ("X", "m", 3), "y": ("Y", "m", 3), "z": ("Z (picked)", "m", 3),
    "z_dsm": ("DSM height", "m", 3), "z_dtm": ("DTM height", "m", 3),
    "length_2d_m": ("Horizontal length", "m", 3), "length_3d_m": ("3D length", "m", 3),
    "surface_length_m": ("Along the surface", "m", 3), "dz_m": ("Height difference", "m", 3),
    "slope_pct": ("Slope", "%", 2), "void_length_m": ("Without data", "m", 2),
    "area_2d_m2": ("Horizontal area", "m²", 2), "surface_area_m2": ("Surface area", "m²", 2),
    "area_3d_m2": ("3D area", "m²", 2), "perimeter_m": ("Perimeter", "m", 2),
    "z_min": ("Lowest", "m", 2), "z_max": ("Highest", "m", 2), "z_mean": ("Mean height", "m", 2),
    "void_area_m2": ("Without data", "m²", 2),
    "length_m": ("Length", "m", 2), "interval_m": ("Interval", "m", 2), "width_m": ("Width", "m", 2),
    "volume_between_m3": ("Volume between DSM and DTM", "m³", 1),
    "cut_m3": ("Cut", "m³", 2), "fill_m3": ("Fill", "m³", 2), "net_m3": ("Net", "m³", 2),
    "uncertainty_m3": ("±", "m³", 2), "area_m2": ("Area", "m²", 2), "base_height_m": ("Base height", "m", 3),
}
PROFILE_ROWS = (("z_min", "Lowest", 2), ("z_max", "Highest", 2), ("climb_m", "Climb", 2),
                ("descent_m", "Descent", 2))
SERIES_COLORS = {"DSM": "#4aa3df", "DTM": "#c0874f"}
EXPORT_FILTER = "GeoPackage (*.gpkg);;CSV (*.csv);;GeoJSON (*.geojson);;DXF (*.dxf)"
# shown first for each kind in the saved list
MAIN_FIGURE = {"point": "z_dsm", "distance": "length_2d_m", "area": "area_2d_m2", "profile": "length_m",
               "sections": "length_m", "volume": "net_m3"}


def result_rows(kind: str, result: dict) -> list[tuple[str, str]]:
    """(label, value with unit) lines for the panel, in the language of the app."""
    out = []
    for key, (lab, unit, nd) in ROWS.items():
        v = result.get(key)
        if v is None or isinstance(v, (dict, list, str)):
            continue
        if key == "void_length_m" and not v or key == "void_area_m2" and not v:
            continue
        if kind == "volume" and key in ("z_min", "z_max"):
            continue
        out.append((tr(lab), f"{number(v, nd)} {unit}".strip()))
    if kind == "profile":
        for surf in ("dsm", "dtm"):
            for key, lab, nd in PROFILE_ROWS:
                v = result.get(f"{key}_{surf}")
                if v is not None:
                    out.append((f"{surf.upper()} · {tr(lab)}", f"{number(v, nd)} m"))
    if kind == "sections" and result.get("n_sections"):
        out.insert(0, (tr("Sections"), str(result["n_sections"])))
    return out


def main_figure(kind: str, result: dict) -> str:
    key = MAIN_FIGURE[kind]
    v = result.get(key)
    if v is None:
        return ""
    lab, unit, nd = ROWS[key]
    return f"{number(v, nd)} {unit}"


def _nice_step(span: float, target: int) -> float:
    raw = max(span, 1e-9) / max(target, 1)
    p = 10 ** math.floor(math.log10(raw))
    for f in (1, 2, 2.5, 5, 10):
        if f * p >= raw:
            return f * p
    return 10 * p


class ProfileChart(QWidget):
    """Height against distance for one or more surfaces; the mouse shows the values under it."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.x = np.zeros(0)
        self.series: dict[str, np.ndarray] = {}
        self.marks: list[float] = []
        self.x_title = ""
        self.hover: float | None = None

    def set_data(self, x, series: dict, x_title: str = "", marks=()):
        self.x = np.asarray(x, float)
        self.series = {k: np.asarray(v, float) for k, v in series.items()}
        self.marks = [float(m) for m in marks]
        self.x_title = x_title
        self.hover = None
        self.update()

    def clear(self):
        self.set_data([], {})

    def _frame(self):
        return QRectF(52, 10, max(10, self.width() - 64), max(10, self.height() - 40))

    def _ranges(self):
        ys = np.concatenate([v[np.isfinite(v)] for v in self.series.values()]) if self.series else np.zeros(0)
        if not len(self.x) or not ys.size:
            return None
        x0, x1 = float(self.x.min()), float(self.x.max())
        y0, y1 = float(ys.min()), float(ys.max())
        pad = max(0.05 * (y1 - y0), 0.25)
        return x0, max(x1, x0 + 1e-6), y0 - pad, y1 + pad

    def paintEvent(self, _):  # noqa: N802
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(c.surface))
        r = self._ranges()
        f = self._frame()
        small = QFont()
        small.setPointSizeF(8)
        p.setFont(small)
        if r is None:
            p.setPen(QColor(c.muted))
            p.drawText(self.rect(), Qt.AlignCenter, tr("No heights here"))
            p.end()
            return
        x0, x1, y0, y1 = r

        def sx(v):
            return f.left() + (v - x0) / (x1 - x0) * f.width()

        def sy(v):
            return f.bottom() - (v - y0) / (y1 - y0) * f.height()

        grid = QPen(QColor(c.border), 1)
        for v in np.arange(math.ceil(y0 / (s := _nice_step(y1 - y0, 4))) * s, y1, s):
            p.setPen(grid)
            p.drawLine(QPointF(f.left(), sy(v)), QPointF(f.right(), sy(v)))
            p.setPen(QColor(c.muted))
            p.drawText(QRectF(0, sy(v) - 8, f.left() - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:g}")
        for v in np.arange(math.ceil(x0 / (s := _nice_step(x1 - x0, 6))) * s, x1 + 1e-9, s):
            p.setPen(grid)
            p.drawLine(QPointF(sx(v), f.top()), QPointF(sx(v), f.bottom()))
            p.setPen(QColor(c.muted))
            p.drawText(QRectF(sx(v) - 30, f.bottom() + 2, 60, 14), Qt.AlignCenter, f"{v:g}")
        p.drawText(QRectF(f.left(), f.bottom() + 15, f.width(), 14), Qt.AlignRight, self.x_title)
        p.setPen(QPen(QColor(c.muted), 1, Qt.DashLine))
        for m in self.marks:
            p.drawLine(QPointF(sx(m), f.top()), QPointF(sx(m), f.bottom()))
        for k, (name, y) in enumerate(self.series.items()):
            col = QColor(SERIES_COLORS.get(name, c.accent))
            path = QPainterPath()
            pen_down = False
            for xi, yi in zip(self.x, y):
                if not math.isfinite(yi):
                    pen_down = False
                    continue
                pt = QPointF(sx(xi), sy(yi))
                if pen_down:
                    path.lineTo(pt)
                else:
                    path.moveTo(pt)
                    pen_down = True
            p.setPen(QPen(col, 1.8))
            p.drawPath(path)
            p.drawText(QRectF(f.left() + 8 + 60 * k, f.top() + 2, 56, 14), Qt.AlignLeft, name)
        if self.hover is not None and x0 <= self.hover <= x1:
            hx = sx(self.hover)
            p.setPen(QPen(QColor(c.text), 1))
            p.drawLine(QPointF(hx, f.top()), QPointF(hx, f.bottom()))
            i = int(np.clip(np.searchsorted(self.x, self.hover), 0, len(self.x) - 1))
            parts = [f"{self.x[i]:.2f} m"]
            for name, y in self.series.items():
                if math.isfinite(y[i]):
                    parts.append(f"{name} {y[i]:.2f}")
            text = "   ".join(parts)
            w = p.fontMetrics().horizontalAdvance(text) + 12
            bx = min(max(hx + 8, f.left()), f.right() - w)
            p.fillRect(QRectF(bx, f.bottom() - 20, w, 16), QColor(0, 0, 0, 150))
            p.setPen(QColor("white"))
            p.drawText(QRectF(bx, f.bottom() - 20, w, 16), Qt.AlignCenter, text)
        p.end()

    def mouseMoveEvent(self, ev):  # noqa: N802
        r = self._ranges()
        if r is None:
            return
        f = self._frame()
        self.hover = r[0] + (ev.position().x() - f.left()) / f.width() * (r[1] - r[0])
        self.update()

    def leaveEvent(self, _):  # noqa: N802
        self.hover = None
        self.update()


class MeasurePanel(QWidget):
    """Tools, options, figures and the saved list; works with a :class:`MapView`."""

    shapes_changed = Signal()

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.project = None
        self.outputs: dict = {}
        self.current = None  # the Measurement shown
        self.section_index = 0
        self.setFixedWidth(340)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(label(tr("Measure"), "h2"))
        tools = QGridLayout()
        tools.setSpacing(6)
        self.group = QButtonGroup(self)
        self.group.setExclusive(False)
        self.tool_buttons: dict[str, QToolButton] = {}
        for i, (key, text, _) in enumerate(TOOLS):
            b = QToolButton()
            b.setText(tr(text))
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonTextOnly)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda on, k=key: self.set_tool(k if on else None))
            self.group.addButton(b)
            self.tool_buttons[key] = b
            tools.addWidget(b, i // 3, i % 3)
        lay.addLayout(tools)
        # options of the active tool
        opts = QGridLayout()
        opts.setHorizontalSpacing(8)
        self.surface_label = label(tr("Surface"), "muted")
        self.surface = QComboBox()
        self.surface.addItem(tr("Surface model (DSM)"), "dsm")
        self.surface.addItem(tr("Terrain model (DTM)"), "dtm")
        opts.addWidget(self.surface_label, 0, 0)
        opts.addWidget(self.surface, 0, 1)
        self.interval_label = label(tr("Interval (m)"), "muted")
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.1, 10000.0)
        self.interval.setValue(10.0)
        self.width_label = label(tr("Width (m)"), "muted")
        self.width = QDoubleSpinBox()
        self.width.setRange(0.2, 10000.0)
        self.width.setValue(20.0)
        opts.addWidget(self.interval_label, 1, 0)
        opts.addWidget(self.interval, 1, 1)
        opts.addWidget(self.width_label, 2, 0)
        opts.addWidget(self.width, 2, 1)
        from topolux.gui.volume_card import BASES

        self.base_label = label(tr("Base"), "muted")
        self.base = QComboBox()
        for key, title in BASES:
            if key != "file":
                self.base.addItem(tr(title), key)
        self.base.currentIndexChanged.connect(self._options_visible)
        self.height_label = label(tr("Base height (m)"), "muted")
        self.height = QDoubleSpinBox()
        self.height.setRange(-12000.0, 12000.0)
        self.height.setDecimals(3)
        opts.addWidget(self.base_label, 3, 0)
        opts.addWidget(self.base, 3, 1)
        opts.addWidget(self.height_label, 4, 0)
        opts.addWidget(self.height, 4, 1)
        opts.setColumnStretch(1, 1)
        lay.addLayout(opts)
        self.hint = label("", "muted", wrap=True)
        lay.addWidget(self.hint)
        lay.addWidget(hline())
        self.title = label("", "h2")
        lay.addWidget(self.title)
        self.figures = label("", None, wrap=True, selectable=True)
        self.figures.setTextFormat(Qt.RichText)
        lay.addWidget(self.figures)
        self.chart = ProfileChart()
        lay.addWidget(self.chart, 1)
        nav = QHBoxLayout()
        self.prev_btn = button("", "flat", "back", lambda: self.show_section(self.section_index - 1))
        self.next_btn = button("", "flat", "next", lambda: self.show_section(self.section_index + 1))
        self.section_label = label("", "muted")
        self.section_label.setAlignment(Qt.AlignCenter)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.section_label, 1)
        nav.addWidget(self.next_btn)
        self.nav = QWidget()
        self.nav.setLayout(nav)
        nav.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.nav)
        files = QHBoxLayout()
        self.csv_btn = button(tr("Save CSV"), "flat", "file", self.save_csv)
        self.dxf_btn = button(tr("Save DXF"), "flat", "file", self.save_dxf)
        files.addWidget(self.csv_btn)
        files.addWidget(self.dxf_btn)
        files.addStretch(1)
        lay.addLayout(files)
        lay.addWidget(hline())
        lay.addWidget(label(tr("Saved measurements"), "h2"))
        self.list = QListWidget()
        self.list.setMinimumHeight(110)
        self.list.currentItemChanged.connect(self._picked)
        lay.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.delete_btn = button(tr("Delete"), "flat", "x", self.delete_current)
        self.export_btn = button(tr("Export…"), "flat", "external", self.export_all)
        row.addWidget(self.delete_btn)
        row.addStretch(1)
        row.addWidget(self.export_btn)
        lay.addLayout(row)
        self.status = label("", "muted", wrap=True)
        lay.addWidget(self.status)
        view.sketch_done.connect(self._sketched)
        self._options_visible()
        self._show(None)

    # -- project ----------------------------------------------------------------------
    def set_project(self, project, outputs: dict) -> None:
        self.project = project
        self.outputs = outputs
        ok = project is not None and "dsm_grid" in outputs
        for b in self.tool_buttons.values():
            b.setEnabled(ok)
        if not ok:
            self.set_tool(None)
        dtm = "dtm_grid" in outputs
        self.surface.model().item(self.surface.findData("dtm")).setEnabled(dtm)
        self.base.model().item(self.base.findData("dtm")).setEnabled(dtm)
        self.status.setText("" if ok else tr("Measuring opens once the surface model (DSM) is ready."))
        self.reload()

    def store(self):
        return self.project.measurements() if self.project is not None else None

    def reload(self, select: int | None = None) -> None:
        store = self.store()
        keep = select if select is not None else (self.current.id if self.current is not None else None)
        self.list.blockSignals(True)
        self.list.clear()
        for m in store or ():
            fig = main_figure(m.kind, m.result)
            it = QListWidgetItem(f"{m.name}  ·  {fig}" if fig else m.name)
            it.setData(Qt.UserRole, m.id)
            it.setToolTip(tr(KIND_TITLES[m.kind]))
            self.list.addItem(it)
            if m.id == keep:
                self.list.setCurrentItem(it)
        self.list.blockSignals(False)
        self.delete_btn.setEnabled(self.list.currentItem() is not None)
        self.export_btn.setEnabled(self.list.count() > 0)
        if keep is not None and self.list.currentItem() is None:
            self._show(None)
        self.shapes_changed.emit()

    def _sketched(self, kind: str, pts: list) -> None:
        """A shape finished on the map: measure it when it came from this panel's tool."""
        if getattr(self, "tool", None) == kind:
            self.measure_shape(kind, pts)

    # -- tools --------------------------------------------------------------------------
    def set_tool(self, key: str | None) -> None:
        for k, b in self.tool_buttons.items():
            b.blockSignals(True)
            b.setChecked(k == key)
            b.blockSignals(False)
        self.view.set_tool(key)
        self.tool = key
        self._options_visible()

    def _options_visible(self, *_):
        key = getattr(self, "tool", None)
        for w in (self.surface_label, self.surface):
            w.setVisible(key in ("distance", "area", "volume"))
        for w in (self.interval_label, self.interval, self.width_label, self.width):
            w.setVisible(key == "sections")
        for w in (self.base_label, self.base):
            w.setVisible(key == "volume")
        for w in (self.height_label, self.height):
            w.setVisible(key == "volume" and self.base.currentData() == "fixed")
        hint = {k: h for k, _, h in TOOLS}.get(key)
        self.hint.setText(tr(hint) + " " + tr("Backspace removes the last point, Esc starts again, right-drag "
                                                "moves the map.") if hint else
                          tr("Choose a tool, then click on the map."))

    def options(self, kind: str) -> dict:
        """Arguments of :meth:`topolux.Project.measure` from the form."""
        opts = {}
        if kind in ("distance", "area", "volume"):
            opts["surface"] = self.surface.currentData()
        if kind == "sections":
            opts.update(interval=self.interval.value(), width=self.width.value())
        if kind == "volume":
            base = self.base.currentData()
            if base == "dtm":
                opts.update(base="surface", base_surface="dtm")
            else:
                opts["base"] = base
            if base == "fixed":
                opts["base_z"] = self.height.value()
        return opts

    # -- measuring --------------------------------------------------------------------------
    def measure_shape(self, kind: str, pts: list) -> None:
        """A shape finished on the map (vertices in map coordinates): measure it and keep it."""
        if self.project is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            m = self.project.measure(kind, np.asarray(pts, float), save=True, source="map", **self.options(kind))
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.status.setText(tr("Could not measure: {err}", err=str(exc)))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText("")
        self.current = m
        self.reload(select=m.id)
        self._show(m)

    def _picked(self, item, _prev=None):
        if item is None or self.project is None:
            self._show(None)
            return
        try:
            m = self.store().get(item.data(Qt.UserRole))
        except KeyError:
            return
        self.delete_btn.setEnabled(True)
        self._show(m)
        self.shapes_changed.emit()

    def details(self, m):
        """Full results of a saved profile or sections, worked out again from the height models."""
        if m.details is None and m.kind in ("profile", "sections"):
            opts = dict(m.options)
            surf = str(opts.pop("surface", "dsm")).lower()
            try:
                m.details = self.project.measure(m.kind, m.coords, surface=surf, **opts).details
            except Exception as exc:  # noqa: BLE001
                self.status.setText(tr("Could not measure: {err}", err=str(exc)))
        return m.details

    def _show(self, m) -> None:
        self.current = m
        self.section_index = 0
        has_chart = m is not None and m.kind in ("profile", "sections")
        self.chart.setVisible(has_chart)
        self.nav.setVisible(m is not None and m.kind == "sections")
        self.csv_btn.setVisible(has_chart)
        self.dxf_btn.setVisible(m is not None and m.kind == "sections")
        if m is None:
            self.title.setText("")
            self.figures.setText(tr("No measurement chosen.") if self.list.count() else "")
            self.chart.clear()
            return
        self.title.setText(m.name)
        result = dict(m.result)
        det = self.details(m) if has_chart else None
        if m.kind == "sections" and det:
            result["n_sections"] = len(det["sections"])
        rows = result_rows(m.kind, result)
        c = theme.colors()
        html = "".join(f"<tr><td style='color:{c.muted}; padding-right:14px'>{a}</td><td align='right'>{b}</td></tr>"
                       for a, b in rows)
        self.figures.setText(f"<table width='100%'>{html}</table>")
        if m.kind == "profile" and det:
            self.chart.set_data(det["chainage"], det["z"], tr("distance (m)"), det["vertex_chainage"][1:-1])
        elif m.kind == "sections" and det:
            self.show_section(0)

    def show_section(self, i: int) -> None:
        m = self.current
        det = m.details if m is not None else None
        if not det or m.kind != "sections" or not det["sections"]:
            return
        i = int(np.clip(i, 0, len(det["sections"]) - 1))
        self.section_index = i
        s = det["sections"][i]
        self.chart.set_data(s["offset"], s["z"], tr("offset from the axis (m)"), [0.0])
        text = tr("Station {st} ({i} of {n})", st=s["label"], i=i + 1, n=len(det["sections"]))
        if "area_between_m2" in s:
            text += f"  ·  {number(s['area_between_m2'], 2)} m²"
        self.section_label.setText(text)
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(i < len(det["sections"]) - 1)
        self.shapes_changed.emit()

    # -- shapes for the map ------------------------------------------------------------------
    def shapes(self) -> list[dict]:
        """Saved measurements to draw: kind, vertices, label, chosen, and the station lines of chosen sections."""
        out = []
        cur = self.current.id if self.current is not None else None
        for m in self.store() or ():
            sh = {"kind": m.kind, "coords": m.coords[:, :2], "label": m.name, "chosen": m.id == cur, "extra": []}
            if m.id == cur and m.kind == "sections" and self.current.details:
                for k, s in enumerate(self.current.details["sections"]):
                    sh["extra"].append((np.column_stack([s["xs"][[0, -1]], s["ys"][[0, -1]]]),
                                        k == self.section_index))
            out.append(sh)
        return out

    # -- files ------------------------------------------------------------------------------------
    def _start_dir(self) -> str:
        cfg = getattr(self.project, "config", None)
        return str(cfg.base_dir) if cfg is not None else ""

    def delete_current(self):
        it = self.list.currentItem()
        if it is None or self.project is None:
            return
        try:
            self.store().remove(it.data(Qt.UserRole))
        except KeyError:
            pass
        self.current = None
        self._show(None)
        self.reload()

    def export_all(self):
        if self.project is None or not self.list.count():
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("Export measurements"),
                                              str(Path(self._start_dir()) / "measurements.gpkg"), EXPORT_FILTER)
        if path:
            self.export_to(path)

    def export_to(self, path) -> Path | None:
        try:
            out = self.project.export_measurements(path)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not save: {err}", err=str(exc)))
            return None
        self.status.setText(tr("Saved {f}", f=Path(out).name))
        return out

    def save_csv(self, path=None):
        from topolux.measure import write_profile_csv, write_sections_csv

        m = self.current
        if m is None or not m.details:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, tr("Save CSV"), str(Path(self._start_dir()) / f"{m.name}.csv"),
                                                  "CSV (*.csv)")
            if not path:
                return None
        out = (write_profile_csv if m.kind == "profile" else write_sections_csv)(path, m.details)
        self.status.setText(tr("Saved {f}", f=Path(out).name))
        return out

    def save_dxf(self, path=None):
        from topolux.measure import write_sections_dxf

        m = self.current
        if m is None or m.kind != "sections" or not m.details:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, tr("Save DXF"), str(Path(self._start_dir()) / f"{m.name}.dxf"),
                                                  "DXF (*.dxf)")
            if not path:
                return None
        try:
            out = write_sections_dxf(path, m.details)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not save: {err}", err=str(exc)))
            return None
        self.status.setText(tr("Saved {f} and the flat drawing next to it", f=Path(out).name))
        return out
