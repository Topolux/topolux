"""Seamline editing on the map: which photo each area of the orthomosaic comes from, and areas given to a
chosen photo.

The orthomosaic step keeps a source map beside the orthomosaic (see :mod:`topolux.raster.seams`); this panel
draws its seamlines (and, on request, a colour per photo) over the map, names the photo under the cursor and
lets you draw an area and pick the photo it should come from. The edits are kept with the project;
"Update orthomosaic" rebuilds only the tiles they change.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QGraphicsPixmapItem,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import theme
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import button, hline, label

OVERLAY_MAX_SIDE = 2400  # cells on the longer side of the seamline overlay
SEAM_COLOR = (255, 214, 64)
EDIT_COLOR = "#ff7a45"


def overlay_rgba(labels: np.ndarray, seams_on: bool, colors_on: bool) -> np.ndarray:
    """RGBA picture of a (subsampled) source map: seam lines and a light colour per photo."""
    from topolux.raster import seams

    out = np.zeros(labels.shape + (4,), np.uint8)
    if colors_on and labels.size:
        pal = seams.photo_colors(int(labels.max()))
        out[..., :3] = pal[labels]
        out[..., 3] = np.where(labels > 0, 80, 0)
    if seams_on:
        m = seams.seam_mask(labels)
        out[m, :3] = SEAM_COLOR
        out[m, 3] = 255
    return out


class SeamsPanel(QWidget):
    """Seamlines, the photo under the cursor, drawn areas with their chosen photo, and the rebuild button."""

    shapes_changed = Signal()
    rebuild_requested = Signal()

    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self.project = None
        self.outputs: dict = {}
        self.source = None  # SourceMap of the orthomosaic
        self.active = False
        self.tool: str | None = None
        self.pending: list | None = None  # area drawn, waiting for a photo
        self.edits: list = []
        self.overlay = QGraphicsPixmapItem()
        self.overlay.setZValue(5)
        self.overlay.setVisible(False)
        view.scene().addItem(self.overlay)
        self._overlay_for = None
        self.setFixedWidth(340)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(label(tr("Seamlines"), "h2"))
        self.show_seams = QCheckBox(tr("Show seamlines"))
        self.show_seams.setChecked(True)
        self.show_seams.toggled.connect(self.refresh_overlay)
        self.show_colors = QCheckBox(tr("Colour each photo's area"))
        self.show_colors.toggled.connect(self.refresh_overlay)
        lay.addWidget(self.show_seams)
        lay.addWidget(self.show_colors)
        self.under = label("", "muted", wrap=True, selectable=True)
        lay.addWidget(self.under)
        lay.addWidget(hline())
        lay.addWidget(label(tr("Take an area from another photo"), "caption"))
        row = QHBoxLayout()
        self.draw_btn = QToolButton()
        self.draw_btn.setText(tr("Draw area"))
        self.draw_btn.setCheckable(True)
        self.draw_btn.setCursor(Qt.PointingHandCursor)
        self.draw_btn.clicked.connect(lambda on: self.set_tool("area" if on else None))
        row.addWidget(self.draw_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.hint = label("", "muted", wrap=True)
        lay.addWidget(self.hint)
        self.choices = QListWidget()
        self.choices.setMinimumHeight(120)
        self.choices.itemDoubleClicked.connect(lambda *_: self.use_choice())
        self.choices.currentRowChanged.connect(lambda *_: self._enable())
        lay.addWidget(self.choices)
        crow = QHBoxLayout()
        self.use_btn = button(tr("Use this photo"), "primary", "check", self.use_choice)
        self.cancel_btn = button(tr("Cancel"), "flat", None, self.cancel_area)
        crow.addWidget(self.use_btn)
        crow.addWidget(self.cancel_btn)
        crow.addStretch(1)
        lay.addLayout(crow)
        lay.addWidget(hline())
        lay.addWidget(label(tr("Edited areas"), "caption"))
        self.list = QListWidget()
        self.list.setMinimumHeight(100)
        self.list.currentRowChanged.connect(lambda *_: (self._enable(), self.shapes_changed.emit()))
        lay.addWidget(self.list)
        erow = QHBoxLayout()
        self.remove_btn = button(tr("Remove"), "flat", "x", self.remove_selected)
        erow.addWidget(self.remove_btn)
        erow.addStretch(1)
        lay.addLayout(erow)
        self.rebuild_btn = button(tr("Update orthomosaic"), "primary", "refresh", self.rebuild_requested.emit,
                                  tip=tr("Builds again only the parts of the orthomosaic the edits change"))
        lay.addWidget(self.rebuild_btn)
        self.status = label("", "muted", wrap=True)
        lay.addWidget(self.status)
        lay.addStretch(1)
        view.sketch_done.connect(self._sketched)
        view.moved.connect(self._moved)
        self._show_choices(False)
        self._enable()

    # -- project --------------------------------------------------------------------------
    def set_project(self, project, outputs: dict) -> None:
        from topolux.raster import seams

        self.project, self.outputs = project, outputs
        ortho = outputs.get("ortho")
        self.source = seams.SourceMap.beside(ortho) if ortho else None
        self._overlay_for = None
        if project is None:
            self.set_tool(None)
        self.reload()
        self.refresh_overlay()

    def reload(self) -> None:
        try:
            self.edits = self.project.source_edits() if self.project is not None else []
        except Exception:  # noqa: BLE001 - a broken edits file shows as no edits
            self.edits = []
        keep = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for k, e in enumerate(self.edits, 1):
            self.list.addItem(QListWidgetItem(f"{k}. {e.photo}  ·  {number(e.area(), 1)} m²"))
        self.list.setCurrentRow(min(keep, self.list.count() - 1))
        self.list.blockSignals(False)
        self._status()
        self._enable()
        self.shapes_changed.emit()

    def _status(self) -> None:
        if self.project is None or "ortho" not in self.outputs:
            self.status.setText(tr("Seamlines show once the orthomosaic is ready."))
        elif self.source is None:
            self.status.setText(tr("Update the orthomosaic once to see which photo each area comes from."))
        elif self.pending_changes():
            self.status.setText(tr("The edits apply when the orthomosaic is updated."))
        else:
            self.status.setText(tr("The orthomosaic is up to date with the edits."))

    def pending_changes(self) -> bool:
        """True when the edits differ from those the orthomosaic was built with."""
        if self.source is None:
            return bool(self.edits)
        import json

        try:
            state = json.loads((self.source.path.parent / "ortho_state.json").read_text())
        except (OSError, ValueError):
            return bool(self.edits)
        return [e.key() for e in self.edits] != state.get("edits", [])

    def _enable(self) -> None:
        ok = self.project is not None and "ortho" in self.outputs
        self.draw_btn.setEnabled(ok)
        self.use_btn.setEnabled(self.pending is not None and self.choices.currentRow() >= 0)
        self.remove_btn.setEnabled(self.list.currentRow() >= 0)
        self.rebuild_btn.setEnabled(ok and (self.pending_changes() or self.source is None))
        self.show_seams.setEnabled(self.source is not None)
        self.show_colors.setEnabled(self.source is not None)

    # -- overlay -------------------------------------------------------------------------
    def refresh_overlay(self, *_) -> None:
        """Draw the seamlines over the map when the panel is open and a layer is shown."""
        from topolux.gui.mapview import to_qimage

        r, sm = self.view.raster, self.source
        on = self.active and sm is not None and r is not None and (self.show_seams.isChecked()
                                                                   or self.show_colors.isChecked())
        if not on:
            self.overlay.setVisible(False)
            return
        key = (str(sm.path), sm.path.stat().st_mtime_ns, self.show_seams.isChecked(), self.show_colors.isChecked(),
               r.geo.x_left, r.geo.y_top, r.geo.res)
        if key != self._overlay_for:
            step = max(1, int(np.ceil(max(sm.rows, sm.cols) / OVERLAY_MAX_SIDE)))
            labels = sm.window(0, 0, sm.rows, sm.cols, step).astype(np.int64)
            rgba = overlay_rgba(labels, self.show_seams.isChecked(), self.show_colors.isChecked())
            self.overlay.setPixmap(QPixmap.fromImage(to_qimage(rgba)))
            scale = step * sm.geo.res / r.geo.res
            self.overlay.setTransform(self.overlay.transform().fromScale(scale, scale))
            self.overlay.setPos((sm.geo.x_left - r.geo.x_left) / r.geo.res, (r.geo.y_top - sm.geo.y_top) / r.geo.res)
            self._overlay_for = key
        self.overlay.setVisible(True)

    def set_active(self, on: bool) -> None:
        self.active = on
        if not on:
            self.set_tool(None)
        self.refresh_overlay()
        self.shapes_changed.emit()

    def _moved(self, x, y, _val) -> None:
        if not self.active or self.source is None:
            return
        try:
            name = self.source.photo_at(x, y)
        except Exception:  # noqa: BLE001 - a broken tile must not break the cursor
            name = None
        self.under.setText(tr("Photo here: {name}", name=name) if name else tr("No photo here"))

    # -- drawing an area -------------------------------------------------------------------
    def set_tool(self, key: str | None) -> None:
        self.draw_btn.blockSignals(True)
        self.draw_btn.setChecked(key == "area")
        self.draw_btn.blockSignals(False)
        self.tool = key
        if key == "area":
            self.view.set_tool("polygon")
            self.hint.setText(tr("Click the corners of the area, double-click the last one."))
        else:
            if self.view.tool == "polygon":
                self.view.set_tool(None)
            if self.pending is None:
                self.hint.setText("")

    def _sketched(self, kind: str, pts: list) -> None:
        if self.tool != "area" or kind != "polygon":
            return
        self.choose_photo(pts)

    def choose_photo(self, pts) -> list:
        """List the photos that see the drawn area (best for its middle first); returns their names."""
        self.set_tool(None)
        self.pending = [tuple(map(float, p[:2])) for p in pts]
        a = np.asarray(self.pending, float)
        cx, cy = float(a[:, 0].mean()), float(a[:, 1].mean())
        try:
            got = self.project.photos_at(cx, cy)
        except Exception as exc:  # noqa: BLE001
            self.hint.setText(str(exc))
            got = []
        now = self.source.photo_at(cx, cy) if self.source is not None else None
        self.choices.clear()
        for c in got:
            text = f"{c.name}  ·  {tr('now')}" if c.name == now else c.name
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, c.name)
            it.setToolTip(tr("{d} from the photo centre", d=f"{100 * c.score:.0f} %"))
            self.choices.addItem(it)
        first = next((k for k, c in enumerate(got) if c.name != now), 0)
        self.choices.setCurrentRow(first if got else -1)
        self.hint.setText(tr("Photos that see the middle of the area, nearest to their centre first:") if got
                          else tr("No photo sees this area."))
        self._show_choices(True)
        self._enable()
        self.shapes_changed.emit()
        return [c.name for c in got]

    def _show_choices(self, on: bool) -> None:
        for w in (self.choices, self.use_btn, self.cancel_btn):
            w.setVisible(on)

    def use_choice(self, name: str | None = None) -> bool:
        """Give the drawn area to the chosen photo and keep the edit with the project."""
        it = self.choices.currentItem()
        name = name or (it.data(Qt.UserRole) if it is not None else None)
        if self.pending is None or not name:
            return False
        try:
            self.project.add_source_edit(name, self.pending)
        except Exception as exc:  # noqa: BLE001
            self.hint.setText(str(exc))
            return False
        self.cancel_area()
        self.reload()
        self.list.setCurrentRow(self.list.count() - 1)
        return True

    def cancel_area(self) -> None:
        self.pending = None
        self.choices.clear()
        self._show_choices(False)
        self.hint.setText("")
        self._enable()
        self.shapes_changed.emit()

    def remove_selected(self) -> None:
        k = self.list.currentRow()
        if k < 0 or self.project is None:
            return
        self.project.remove_source_edit(k)
        self.reload()

    # -- shapes on the map -------------------------------------------------------------------
    def shapes(self) -> list[dict]:
        if not self.active:
            return []
        c = theme.colors()
        out = []
        sel = self.list.currentRow()
        for k, e in enumerate(self.edits):
            out.append({"kind": "polygon", "coords": e.ring, "holes": e.holes, "label": f"{k + 1}. {e.photo}",
                        "color": EDIT_COLOR, "chosen": k == sel})
        if self.pending is not None:
            out.append({"kind": "polygon", "coords": self.pending, "label": tr("New area"), "color": c.accent,
                        "chosen": True})
        return out
