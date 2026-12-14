"""Results page card: cut and fill volume inside polygons (stockpiles, pits, earthworks)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
)

from topolux.gui.i18n import number, tr
from topolux.gui.widgets import Card, button, label

POLYGON_FILTER = "Polygons (*.gpkg *.geojson *.json *.kml *.kmz *.dxf)"
# base choice -> (title, base for Project.volume, second surface)
BASES = (
    ("triangulated", "Surface through the polygon corners"),
    ("lowest", "Lowest height on the boundary"),
    ("mean", "Mean height on the boundary"),
    ("fixed", "Fixed height"),
    ("dtm", "Terrain model (DTM)"),
    ("file", "Another surface (GeoTIFF)"),
)
COLUMNS = ("Polygon", "Area (m²)", "Cut (m³)", "Fill (m³)", "Net (m³)", "± (m³)")


class VolumeCard(Card):
    """Pick a polygon file and a base; the table lists cut, fill and net volume per polygon."""

    def __init__(self, parent=None):
        super().__init__(tr("Volume"), tr("Cut and fill inside polygons from a GeoPackage, GeoJSON, KML or DXF file"),
                         parent=parent)
        self.project = None
        self.rows: list[dict] = []
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.path = QLineEdit()
        self.path.setPlaceholderText(tr("Polygon file"))
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(button(tr("Browse…"), "flat", "folder", self._browse))
        grid.addWidget(label(tr("Polygons")), 0, 0)
        grid.addLayout(row, 0, 1)
        self.surface = QComboBox()
        self.surface.addItem(tr("Surface model (DSM)"), "dsm")
        self.surface.addItem(tr("Terrain model (DTM)"), "dtm")
        grid.addWidget(label(tr("Measured surface")), 1, 0)
        grid.addWidget(self.surface, 1, 1)
        self.base = QComboBox()
        for key, title in BASES:
            self.base.addItem(tr(title), key)
        self.base.currentIndexChanged.connect(self._base_changed)
        grid.addWidget(label(tr("Base")), 2, 0)
        grid.addWidget(self.base, 2, 1)
        self.height_label = label(tr("Base height (m)"))
        self.height = QDoubleSpinBox()
        self.height.setRange(-12000.0, 12000.0)
        self.height.setDecimals(3)
        grid.addWidget(self.height_label, 3, 0)
        grid.addWidget(self.height, 3, 1)
        self.other_label = label(tr("Other surface"))
        self.other = QLineEdit()
        self.other.setPlaceholderText(tr("Height GeoTIFF, e.g. the DSM of another date"))
        orow = QHBoxLayout()
        orow.addWidget(self.other, 1)
        self.other_btn = button(tr("Browse…"), "flat", "folder", self._browse_other)
        orow.addWidget(self.other_btn)
        grid.addWidget(self.other_label, 4, 0)
        grid.addLayout(orow, 4, 1)
        grid.setColumnStretch(1, 1)
        self.add(grid)
        act = QHBoxLayout()
        self.status = label("", "muted", wrap=True)
        act.addWidget(self.status, 1)
        self.calc_btn = button(tr("Calculate"), "primary", "check", self.calculate)
        act.addWidget(self.calc_btn)
        self.add(act)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([tr(c) for c in COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setVisible(False)
        self.add(self.table)
        self._base_changed()

    def set_project(self, project, outputs: dict) -> None:
        self.project = project
        has = "dsm_grid" in outputs
        self.setVisible(has)
        idx = self.surface.findData("dtm")
        self.surface.model().item(idx).setEnabled("dtm_grid" in outputs)
        self.base.model().item(self.base.findData("dtm")).setEnabled("dtm_grid" in outputs)

    def _base_changed(self, *_):
        key = self.base.currentData()
        for w in (self.height_label, self.height):
            w.setVisible(key == "fixed")
        for w in (self.other_label, self.other, self.other_btn):
            w.setVisible(key == "file")

    def _start_dir(self) -> str:
        cfg = getattr(self.project, "config", None)
        return str(cfg.base_dir) if cfg is not None else ""

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("Polygon file"), self._start_dir(), tr(POLYGON_FILTER))
        if path:
            self.path.setText(path)

    def _browse_other(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("Other surface"), self._start_dir(), "GeoTIFF (*.tif *.tiff)")
        if path:
            self.other.setText(path)

    def options(self) -> dict:
        """Arguments of :meth:`topolux.Project.volume` from the form."""
        key = self.base.currentData()
        opts = {"surface": self.surface.currentData(), "base": key}
        if key == "fixed":
            opts["base_z"] = self.height.value()
        elif key in ("dtm", "file"):
            opts["base"] = "surface"
            opts["base_surface"] = "dtm" if key == "dtm" else self.other.text().strip()
        return opts

    def calculate(self):
        poly = self.path.text().strip()
        if self.project is None or not poly:
            self.status.setText(tr("Choose a polygon file first."))
            return
        opts = self.options()
        if opts.get("base_surface") == "":
            self.status.setText(tr("Choose the other surface first."))
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.rows = self.project.volume(Path(poly), **opts)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.rows = []
            self.status.setText(tr("Could not calculate: {err}", err=str(exc)))
        else:
            self.status.setText(tr("{n} polygons", n=len(self.rows)) if len(self.rows) != 1 else "")
        finally:
            QApplication.restoreOverrideCursor()
        self._fill()

    def _fill(self):
        t = self.table
        t.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            vals = [str(r["polygon"]), number(r["area_m2"], 1), number(r["cut_m3"], 1), number(r["fill_m3"], 1),
                    number(r["net_m3"], 1), number(r["uncertainty_m3"], 1)]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(i, j, it)
        t.setVisible(bool(self.rows))
        t.resizeRowsToContents()
        t.setFixedHeight(min(320, t.horizontalHeader().sizeHint().height() + t.verticalHeader().length() + 14))
