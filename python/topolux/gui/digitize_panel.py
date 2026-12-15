"""Drawing vector layers on the map: points, lines and polygons with attributes.

The map draws what you click (see :class:`topolux.gui.mapview.MapView`);
this panel keeps the shapes in the project's layers
(:meth:`topolux.Project.vectors`), shows their attributes in a table, moves
vertices, snaps to other shapes, takes heights from the DSM or DTM, works
out index statistics per polygon and makes application maps, and imports
and exports GIS and CAD files.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from topolux.gui.i18n import number, tr
from topolux.gui.widgets import button, hline, label

GEOMETRY_TITLES = (("Polygon", "Polygons"), ("LineString", "Lines"), ("Point", "Points"))
TOOL_OF = {"Point": "point", "LineString": "line", "Polygon": "polygon"}
KIND_OF = {"Point": "point", "LineString": "line", "Polygon": "polygon"}
COLORS = (("#ffb020", "Amber"), ("#3fa7ff", "Blue"), ("#ff5a5f", "Red"), ("#5fd068", "Green"),
          ("#c77dff", "Purple"), ("#00c2c7", "Teal"), ("#ff8fab", "Pink"), ("#f4e04d", "Yellow"),
          ("#ffffff", "White"))
FIELD_TYPES = (("TEXT", "Text"), ("INTEGER", "Whole number"), ("REAL", "Decimal number"))
HINTS = {
    "Point": "Click to place a point.",
    "LineString": "Click along the line, double-click the last point.",
    "Polygon": "Click the corners, double-click the last one.",
}
IMPORT_FILTER = "Vector files (*.gpkg *.geojson *.json *.kml *.kmz *.dxf *.shp)"
EXPORT_FILTER = "Shapefile (*.shp);;GeoPackage (*.gpkg);;DXF (*.dxf);;GeoJSON (*.geojson)"
RASTER_TITLES = {"temperature": "Temperature", "dsm": "Surface model (DSM)", "dtm": "Terrain model (DTM)"}


def swatch(color: str, size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(color))
    return QIcon(pm)


def parse_rates(text: str) -> list[float] | None:
    """``"120, 100, 80"`` as numbers; None when empty. A decimal comma works with ``;`` between rates."""
    text = text.strip()
    if not text:
        return None
    parts = re.split(r"[;\s]+", text) if ";" in text else re.split(r"[,\s]+", text)
    return [float(p.replace(",", ".")) for p in parts if p]


def keep_heights(old: np.ndarray, new: list) -> np.ndarray:
    """New vertices (x, y) with the heights of the old vertices they did not move from; NaN for the others."""
    new = np.asarray(new, float)[:, :2]
    if old.shape[1] < 3:
        return new
    z = np.full(len(new), np.nan)
    for i, (x, y) in enumerate(new):
        d = np.hypot(old[:, 0] - x, old[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] < 1e-9:
            z[i] = old[j, 2]
    return np.column_stack([new, z]) if np.isfinite(z).any() else new


class DigitizePanel(QWidget):
    """Layers, drawing tools, attribute table, statistics and files; works with a :class:`MapView`."""

    shapes_changed = Signal()

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.project = None
        self.outputs: dict = {}
        self.tool: str | None = None  # "draw" or "edit"
        self.active = True  # clicks on the map choose shapes; off while another panel uses the map
        self.selected: int | None = None
        self._filling = False
        self.setFixedWidth(360)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(14, 0, 6, 0)
        lay.setSpacing(8)
        lay.addWidget(label(tr("Digitize"), "h2"))
        # layers
        row = QHBoxLayout()
        self.layer_pick = QComboBox()
        self.layer_pick.currentIndexChanged.connect(self._layer_changed)
        row.addWidget(self.layer_pick, 1)
        self.new_btn = button("", "flat", "plus", lambda: self.show_new_form(True), tip=tr("New layer"))
        self.del_layer_btn = button("", "flat", "x", self.delete_layer, tip=tr("Delete layer"))
        row.addWidget(self.new_btn)
        row.addWidget(self.del_layer_btn)
        lay.addLayout(row)
        self.new_form = QWidget()
        nf = QGridLayout(self.new_form)
        nf.setContentsMargins(0, 0, 0, 0)
        nf.setHorizontalSpacing(8)
        self.new_name = QLineEdit()
        self.new_name.setPlaceholderText(tr("Layer name"))
        self.new_geom = QComboBox()
        for key, title in GEOMETRY_TITLES:
            self.new_geom.addItem(tr(title), key)
        self.new_color = QComboBox()
        for col, title in COLORS:
            self.new_color.addItem(swatch(col), tr(title), col)
        nf.addWidget(self.new_name, 0, 0, 1, 2)
        nf.addWidget(self.new_geom, 1, 0)
        nf.addWidget(self.new_color, 1, 1)
        fr = QHBoxLayout()
        fr.addStretch(1)
        fr.addWidget(button(tr("Cancel"), "flat", None, lambda: self.show_new_form(False)))
        self.create_btn = button(tr("Create layer"), "primary", "check", self._create_clicked)
        fr.addWidget(self.create_btn)
        nf.addLayout(fr, 2, 0, 1, 2)
        lay.addWidget(self.new_form)
        # tools
        tools = QHBoxLayout()
        self.draw_btn = button(tr("Draw"), "flat", "pen", tip=tr("Add shapes to the layer by clicking on the map"))
        self.draw_btn.setCheckable(True)
        self.draw_btn.toggled.connect(lambda on: self.set_tool("draw" if on else None))
        self.edit_btn = button(tr("Edit vertices"), "flat", "target",
                               tip=tr("Drag a vertex to move it, click an edge to add one, right-click to remove one"))
        self.edit_btn.setCheckable(True)
        self.edit_btn.toggled.connect(lambda on: self.set_tool("edit" if on else None))
        self.del_feat_btn = button(tr("Delete"), "flat", "x", self.delete_feature, tip=tr("Delete the chosen shape"))
        tools.addWidget(self.draw_btn)
        tools.addWidget(self.edit_btn)
        tools.addStretch(1)
        tools.addWidget(self.del_feat_btn)
        lay.addLayout(tools)
        opts = QGridLayout()
        opts.setHorizontalSpacing(8)
        self.snap = QCheckBox(tr("Snap to vertices and edges"))
        self.snap.setChecked(True)
        self.snap.toggled.connect(self._snap_toggled)
        opts.addWidget(self.snap, 0, 0, 1, 2)
        opts.addWidget(label(tr("Heights"), "muted"), 1, 0)
        self.heights = QComboBox()
        self.heights.addItem(tr("None (2D)"), None)
        self.heights.addItem(tr("Surface model (DSM)"), "dsm")
        self.heights.addItem(tr("Terrain model (DTM)"), "dtm")
        self.heights.setToolTip(tr("Vertices get their height from this model and are saved in 3D"))
        opts.addWidget(self.heights, 1, 1)
        opts.setColumnStretch(1, 1)
        lay.addLayout(opts)
        self.hint = label("", "muted", wrap=True)
        lay.addWidget(self.hint)
        # attribute table
        self.table = QTableWidget(0, 1)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(150)
        self.table.itemChanged.connect(self._cell_changed)
        self.table.itemSelectionChanged.connect(self._row_changed)
        lay.addWidget(self.table, 1)
        fld = QHBoxLayout()
        self.field_name = QLineEdit()
        self.field_name.setPlaceholderText(tr("New field"))
        self.field_type = QComboBox()
        for key, title in FIELD_TYPES:
            self.field_type.addItem(tr(title), key)
        self.add_field_btn = button(tr("Add"), "flat", "plus", self._add_field_clicked)
        fld.addWidget(self.field_name, 1)
        fld.addWidget(self.field_type)
        fld.addWidget(self.add_field_btn)
        lay.addLayout(fld)
        # index statistics and application maps (polygon layers)
        self.analysis = QWidget()
        al = QVBoxLayout(self.analysis)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(6)
        al.addWidget(hline())
        al.addWidget(label(tr("Statistics per polygon"), "h2"))
        sr = QHBoxLayout()
        self.raster = QComboBox()
        sr.addWidget(self.raster, 1)
        self.stats_btn = button(tr("Compute"), "flat", "report", self.run_stats,
                                tip=tr("Mean, lowest, highest and spread inside each polygon, saved in the table"))
        sr.addWidget(self.stats_btn)
        al.addLayout(sr)
        al.addWidget(label(tr("Application map"), "h2"))
        ag = QGridLayout()
        ag.setHorizontalSpacing(8)
        ag.addWidget(label(tr("Cell size (m)"), "muted"), 0, 0)
        self.cell = QDoubleSpinBox()
        self.cell.setRange(0.5, 1000.0)
        self.cell.setValue(10.0)
        ag.addWidget(self.cell, 0, 1)
        ag.addWidget(label(tr("Zones"), "muted"), 1, 0)
        self.zones = QSpinBox()
        self.zones.setRange(1, 9)
        self.zones.setValue(3)
        ag.addWidget(self.zones, 1, 1)
        ag.addWidget(label(tr("Zoning"), "muted"), 2, 0)
        self.method = QComboBox()
        self.method.addItem(tr("Equal areas"), "quantile")
        self.method.addItem(tr("Equal index ranges"), "equal")
        ag.addWidget(self.method, 2, 1)
        ag.addWidget(label(tr("Rates"), "muted"), 3, 0)
        self.rates = QLineEdit()
        self.rates.setPlaceholderText(tr("e.g. 120, 100, 80 (lowest index first)"))
        ag.addWidget(self.rates, 3, 1)
        ag.setColumnStretch(1, 1)
        al.addLayout(ag)
        mr = QHBoxLayout()
        mr.addStretch(1)
        self.map_btn = button(tr("Make map"), "flat", "layers", self.make_map,
                              tip=tr("Grid cells over the polygons, grouped into zones by their mean index"))
        mr.addWidget(self.map_btn)
        al.addLayout(mr)
        lay.addWidget(self.analysis)
        lay.addWidget(hline())
        files = QHBoxLayout()
        self.import_btn = button(tr("Import…"), "flat", "folder", self.import_file)
        self.export_btn = button(tr("Export…"), "flat", "external", self.export_file)
        files.addWidget(self.import_btn)
        files.addStretch(1)
        files.addWidget(self.export_btn)
        lay.addLayout(files)
        self.status = label("", "muted", wrap=True)
        self.status.setTextFormat(Qt.RichText)
        lay.addWidget(self.status)
        lay.addStretch(1)
        view.sketch_done.connect(self._sketched)
        view.edit_changed.connect(self._edited)
        view.picked.connect(self._picked)
        self.show_new_form(False)
        self._enable()

    # -- project ----------------------------------------------------------------------
    def set_project(self, project, outputs: dict) -> None:
        self.project = project
        self.outputs = outputs
        if project is None:
            self.set_tool(None)
        for key, art in (("dsm", "dsm_grid"), ("dtm", "dtm_grid")):
            self.heights.model().item(self.heights.findData(key)).setEnabled(art in outputs)
            if self.heights.currentData() == key and art not in outputs:
                self.heights.setCurrentIndex(0)
        self.raster.clear()
        if project is not None:
            try:
                rasters = project.index_rasters()
            except Exception:  # noqa: BLE001 - no run yet
                rasters = {}
            for key in rasters:
                if key != "reflectance":  # several bands: the command line and the API take a band number
                    self.raster.addItem(tr(RASTER_TITLES[key]) if key in RASTER_TITLES else key.upper(), key)
            idx = self.raster.findData("ndvi")
            self.raster.setCurrentIndex(max(idx, 0))
        self.reload()

    def store(self):
        vectors = getattr(self.project, "vectors", None)  # None until a project is open
        return vectors() if vectors is not None else None

    def layer(self):
        name = self.layer_pick.currentData()
        store = self.store()
        if store is None or name is None:
            return None
        try:
            return store.layer(name)
        except KeyError:
            return None

    def reload(self, select_layer: str | None = None, select: int | None = None) -> None:
        store = self.store()
        keep = select_layer or self.layer_pick.currentData()
        self.layer_pick.blockSignals(True)
        self.layer_pick.clear()
        for ly in store or ():
            self.layer_pick.addItem(swatch(ly.color), f"{ly.name}  ·  {len(ly.features)}", ly.name)
        i = self.layer_pick.findData(keep) if keep is not None else -1
        self.layer_pick.setCurrentIndex(i if i >= 0 else (0 if self.layer_pick.count() else -1))
        self.layer_pick.blockSignals(False)
        if select is not None:
            self.selected = select
        lay = self.layer()
        if lay is not None and self.selected is not None and self.selected not in {f.id for f in lay.features}:
            self.selected = None
        self._fill_table()
        self._enable()
        self._snap_targets()
        if self.tool is not None:
            self.set_tool(self.tool)  # the layer or the shape may have changed
        self.shapes_changed.emit()

    def _layer_changed(self, *_):
        self.selected = None
        self._fill_table()
        self._enable()
        self._snap_targets()
        if self.tool is not None:
            self.set_tool(self.tool)
        self.shapes_changed.emit()

    def _enable(self):
        lay = self.layer()
        ok = self.store() is not None
        for w in (self.new_btn, self.import_btn):
            w.setEnabled(ok)
        has = lay is not None
        for w in (self.del_layer_btn, self.draw_btn, self.add_field_btn, self.field_name, self.export_btn):
            w.setEnabled(has)
        self.edit_btn.setEnabled(has and self.selected is not None)
        self.del_feat_btn.setEnabled(has and self.selected is not None)
        poly = has and lay.geometry == "Polygon" and bool(lay.features)
        self.analysis.setVisible(has and lay.geometry == "Polygon")
        for w in (self.stats_btn, self.map_btn):
            w.setEnabled(poly and self.raster.count() > 0)
        if self.tool is None:
            self.hint.setText(tr("Make a layer, then draw on the map.") if ok and not has else
                              tr("Choose Draw to add shapes, or a row to work on one.") if has else
                              tr("Drawing opens once the project has a map."))

    # -- layers ----------------------------------------------------------------------------
    def show_new_form(self, on: bool) -> None:
        self.new_form.setVisible(on)
        if on:
            store = self.store()
            self.new_name.setText(store.unique_name(tr("Layer")) if store is not None else "")
            self.new_color.setCurrentIndex(len(store or ()) % (len(COLORS) - 1))
            self.new_name.setFocus()
            self.new_name.selectAll()

    def _create_clicked(self):
        self.new_layer(self.new_name.text(), self.new_geom.currentData(), self.new_color.currentData())

    def new_layer(self, name: str, geometry: str, color: str | None = None):
        if self.project is None:
            return None
        try:
            lay = self.store().add_layer(name, geometry, color)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.status.setText(tr("Could not make the layer: {err}", err=str(exc)))
            return None
        self.status.setText("")
        self.show_new_form(False)
        self.reload(select_layer=lay.name)
        self.draw_btn.setChecked(True)
        return lay

    def delete_layer(self):
        lay = self.layer()
        if lay is None:
            return
        self.set_tool(None)
        self.store().remove_layer(lay.name)
        self.selected = None
        self.status.setText(tr("Deleted layer {name}", name=lay.name))
        self.reload()

    # -- the table ---------------------------------------------------------------------------
    def _fill_table(self):
        lay = self.layer()
        self._filling = True
        self.table.blockSignals(True)
        self.table.clear()
        fields = list(lay.fields) if lay is not None else []
        self.table.setColumnCount(1 + len(fields))
        self.table.setHorizontalHeaderLabels(["#", *fields])
        feats = lay.features if lay is not None else []
        self.table.setRowCount(len(feats))
        sel_row = None
        for r, f in enumerate(feats):
            it = QTableWidgetItem(str(f.id))
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            it.setData(Qt.UserRole, f.id)
            self.table.setItem(r, 0, it)
            for c, k in enumerate(fields, 1):
                v = f.props.get(k)
                text = "" if v is None else (number(v, 3).replace(" ", "") if lay.fields[k] == "REAL" else str(v))
                self.table.setItem(r, c, QTableWidgetItem(text))
            if f.id == self.selected:
                sel_row = r
        self.table.resizeColumnToContents(0)
        if sel_row is not None:
            self.table.selectRow(sel_row)
        self.table.blockSignals(False)
        self._filling = False

    def _row_changed(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        fid = self.table.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None
        if fid == self.selected:
            return
        self.selected = fid
        self._enable()
        if self.tool == "edit":
            self.set_tool("edit" if fid is not None else None)
        self._snap_targets()
        self.shapes_changed.emit()

    def select_feature(self, fid: int | None) -> None:
        self.selected = fid
        self._fill_table()
        self._row_changed()
        self._enable()
        self._snap_targets()
        if self.tool == "edit":
            self.set_tool("edit" if fid is not None else None)
        self.shapes_changed.emit()

    def _cell_changed(self, item):
        if self._filling or item.column() == 0:
            return
        lay = self.layer()
        fid = self.table.item(item.row(), 0).data(Qt.UserRole)
        field = list(lay.fields)[item.column() - 1]
        try:
            self.store().set_value(lay.name, fid, field, item.text())
            self.status.setText("")
        except Exception as exc:  # noqa: BLE001 - shown to the user, the old value comes back
            self.status.setText(tr("{field}: {err}", field=field, err=str(exc)))
        self._fill_table()

    def _add_field_clicked(self):
        self.add_field(self.field_name.text(), self.field_type.currentData())

    def add_field(self, name: str, ftype: str = "TEXT") -> bool:
        lay = self.layer()
        if lay is None:
            return False
        try:
            self.store().add_field(lay.name, name, ftype)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not add the field: {err}", err=str(exc)))
            return False
        self.field_name.clear()
        self.status.setText("")
        self._fill_table()
        return True

    # -- drawing -------------------------------------------------------------------------------
    def set_tool(self, tool: str | None) -> None:
        lay = self.layer()
        if lay is None or (tool == "edit" and self.selected is None):
            tool = None
        self.tool = tool
        for b, key in ((self.draw_btn, "draw"), (self.edit_btn, "edit")):
            b.blockSignals(True)
            b.setChecked(tool == key)
            b.blockSignals(False)
        self.view.end_edit()
        if tool == "draw":
            self.view.set_tool(TOOL_OF[lay.geometry])
            self.hint.setText(tr(HINTS[lay.geometry]) + " " +
                              tr("Backspace removes the last point, Esc starts again, right-drag moves the map."))
        elif tool == "edit":
            if self.view.tool is not None:
                self.view.set_tool(None)
            f = lay.get(self.selected)
            self.view.begin_edit(f.parts[0][:, :2], lay.geometry == "Polygon")
            self.hint.setText(tr("Drag a vertex to move it, click an edge to add one, right-click a vertex to "
                                 "remove it. Esc ends editing."))
        else:
            if self.view.tool in TOOL_OF.values():
                self.view.set_tool(None)
            self._enable()
        self._snap_targets()

    def _snap_targets(self):
        targets = []
        store = self.store()
        cur = self.layer()
        for ly in store or ():
            for f in ly.features:
                if self.tool == "edit" and cur is not None and ly.name == cur.name and f.id == self.selected:
                    continue
                for p in f.parts:
                    targets.append((p[:, :2], ly.geometry == "Polygon"))
        self.view.snap_targets = targets
        self.view.snapping = self.snap.isChecked()

    def _snap_toggled(self, on: bool):
        self.view.snapping = on

    def _sketched(self, kind: str, pts: list) -> None:
        lay = self.layer()
        if self.tool != "draw" or lay is None or kind != TOOL_OF[lay.geometry]:
            return
        self.add_shape(pts)

    def add_shape(self, pts) -> int | None:
        """Keep a shape drawn on the map (vertices in map coordinates) in the current layer."""
        lay = self.layer()
        if lay is None:
            return None
        pts = np.asarray(pts, float)
        coords = pts[0] if lay.geometry == "Point" else pts
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            f = self.project.add_vector(lay.name, coords, height=self.heights.currentData())
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.status.setText(tr("Could not add the shape: {err}", err=str(exc)))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(tr("Added shape {n} to {layer}", n=f.id, layer=lay.name))
        self.reload(select=f.id)
        return f.id

    def _edited(self, pts: list) -> None:
        lay = self.layer()
        if self.tool != "edit" or lay is None or self.selected is None:
            return
        f = lay.get(self.selected)
        src = self.heights.currentData()
        if src:
            from topolux.digitize import drape

            surf = self.project.surfaces().get(src.upper())
            outer = drape([pts], surf)[0] if surf is not None else np.asarray(pts, float)
        else:
            outer = keep_heights(f.parts[0], pts)
        parts = [outer, *f.parts[1:]] if lay.geometry == "Polygon" else [outer]
        if lay.geometry == "Point":
            parts = [outer[:1]]
        try:
            self.store().set_geometry(lay.name, f.id, parts)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not change the shape: {err}", err=str(exc)))
            return
        self.status.setText("")
        self._snap_targets()
        self.shapes_changed.emit()

    def delete_feature(self):
        lay = self.layer()
        if lay is None or self.selected is None:
            return
        self.store().remove_feature(lay.name, self.selected)
        self.status.setText(tr("Deleted shape {n}", n=self.selected))
        self.selected = None
        if self.tool == "edit":
            self.set_tool(None)
        self.reload()

    def _picked(self, x: float, y: float) -> None:
        """A click on the map with no tool on: choose the shape of the current layer under it."""
        lay = self.layer()
        if lay is None or not self.active:  # the measuring panel has the map
            return
        fid = self.feature_at(x, y)
        if fid is not None:
            self.select_feature(fid)

    def feature_at(self, x: float, y: float, px: float = 8.0) -> int | None:
        from topolux import accel
        from topolux.digitize import snap
        from topolux.vector.model import Feature, polygon_rings

        lay = self.layer()
        if lay is None:
            return None
        tol = px * self.view.map_per_px()
        best = None
        for f in reversed(lay.features):  # the last drawn is on top
            hit = snap(x, y, tol, [(p[:, :2], lay.geometry == "Polygon") for p in f.parts])
            if hit is not None:
                d = float(np.hypot(hit[0] - x, hit[1] - y))
                if best is None or d < best[0]:
                    best = (d, f.id)
        if best is not None:
            return best[1]
        if lay.geometry == "Polygon":
            for f in reversed(lay.features):
                xy, off = polygon_rings([Feature("Polygon", f.parts)])
                if len(off) > 1 and accel.points_in_polygon(np.array([[x, y]]), xy, off)[0]:
                    return f.id
        return None

    # -- statistics and application maps ------------------------------------------------------
    def run_stats(self):
        lay = self.layer()
        key = self.raster.currentData()
        if lay is None or key is None:
            return None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rows = self.project.vector_stats(lay.name, key, save=True)
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not compute: {err}", err=str(exc)))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        means = [r["mean"] for r in rows if r["mean"] is not None]
        text = tr("{name}: saved in the table for {n} polygons", name=self.raster.currentText(), n=len(rows))
        if means:
            text += "<br>" + tr("Mean {lo} to {hi}", lo=number(min(means), 3), hi=number(max(means), 3))
        self.status.setText(text)
        self._fill_table()
        return rows

    def make_map(self):
        lay = self.layer()
        key = self.raster.currentData()
        if lay is None or key is None:
            return None
        try:
            rates = parse_rates(self.rates.text())
        except ValueError:
            self.status.setText(tr("Rates: give one number per zone, e.g. 120, 100, 80"))
            return None
        if rates is not None and len(rates) != self.zones.value():
            self.status.setText(tr("Rates: give {n} numbers, one per zone", n=self.zones.value()))
            return None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            r = self.project.prescription_map(lay.name, key, cell=self.cell.value(), zones=self.zones.value(),
                                              method=self.method.currentData(), rates=rates,
                                              layer=tr("{layer} application map", layer=lay.name))
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not make the map: {err}", err=str(exc)))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        lines = []
        for z in r["zones"]:
            line = tr("Zone {z}: {ha} ha, mean {m}", z=z["zone"], ha=number(z["area_m2"] / 10000, 2),
                      m=number(z["index_mean"], 3) if z["index_mean"] is not None else "-")
            if z["rate"] is not None:
                line += " · " + tr("rate {r}, total {t}", r=number(z["rate"], 1), t=number(z["amount"], 1))
            lines.append(line)
        self.selected = None
        self.reload(select_layer=r["layer"])
        self.status.setText("<br>".join([tr("Made {layer}; Export… saves it for the machine.", layer=r["layer"]),
                                         *lines]))
        return r

    # -- shapes for the map -------------------------------------------------------------------------
    def shapes(self) -> list[dict]:
        """Every layer's shapes to draw: kind, vertices, holes, colour (by zone on application maps), chosen."""
        from topolux.digitize import zone_color

        out = []
        cur = self.layer_pick.currentData()
        for ly in self.store() or ():
            zones = None
            if ly.fields.get("zone") == "INTEGER":
                zs = [f.props.get("zone") for f in ly.features if isinstance(f.props.get("zone"), int)]
                zones = max(zs) if zs else None
            for f in ly.features:
                chosen = ly.name == cur and f.id == self.selected
                if chosen and self.tool == "edit":
                    continue  # the editing handles show it
                color = ly.color
                if zones and isinstance(f.props.get("zone"), int):
                    color = zone_color(f.props["zone"], zones)
                out.append({"kind": KIND_OF[ly.geometry], "coords": f.parts[0][:, :2],
                            "holes": [p[:, :2] for p in f.parts[1:]], "color": color, "chosen": chosen,
                            "label": f"{ly.name} {f.id}" if chosen else "", "extra": []})
        return out

    # -- files ---------------------------------------------------------------------------------------
    def _start_dir(self) -> str:
        cfg = getattr(self.project, "config", None)
        return str(cfg.base_dir) if cfg is not None else ""

    def import_file(self):
        if self.project is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("Import vector file"), self._start_dir(), tr(IMPORT_FILTER))
        if path:
            self.import_from(path)

    def import_from(self, path) -> list[str]:
        try:
            names = self.project.import_vectors(Path(path))
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not import: {err}", err=str(exc)))
            return []
        self.status.setText(tr("Imported {names}", names=", ".join(names)))
        self.selected = None
        self.reload(select_layer=names[0])
        return names

    def export_file(self):
        lay = self.layer()
        if lay is None:
            return
        start = str(Path(self._start_dir()) / f"{lay.name}.shp")
        path, _ = QFileDialog.getSaveFileName(self, tr("Export layer"), start, EXPORT_FILTER)
        if path:
            self.export_to(path)

    def export_to(self, path, all_layers: bool = False):
        lay = self.layer()
        if lay is None:
            return None
        try:
            out = self.project.export_vectors(Path(path), None if all_layers else [lay.name])
        except Exception as exc:  # noqa: BLE001
            self.status.setText(tr("Could not save: {err}", err=str(exc)))
            return None
        self.status.setText(tr("Saved {f}", f=Path(out[0] if isinstance(out, list) else out).name))
        return out
