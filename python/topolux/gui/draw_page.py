"""3D drawing page: the textured mesh and the oblique photos side by side.

The mesh is drawn on the graphics card when it works (OpenGL 3.3, see
:mod:`topolux.view.gl`), otherwise by the C++ renderer into an image, as in
the 3D view. A large mesh is drawn simplified while the view moves and above
the face budget (:mod:`topolux.view.meshlod`); picking and snapping always use
the full mesh. A click on the mesh or in a photo adds a vertex: the click
becomes a ray that is cut with the mesh, and it snaps to a drawn vertex or a
mesh corner within a few pixels, otherwise to an edge. The photos that see
the last vertex are listed best first (near and head-on), so the operator
can place the next corner in the photo where it is clearest. Drawings go to
the project's vector layers; the cadastre layers can be added in one click.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGraphicsPathItem,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QStackedLayout,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import theme
from topolux.gui.i18n import language, number, tr
from topolux.gui.widgets import button, label

SNAP_PX = 10.0
GEOMETRY = {"Point": "Point", "LineString": "Line", "Polygon": "Polygon"}
ROOF_TITLES = {"flat": "Flat roof", "shed": "Shed roof", "gable": "Gable roof", "hip": "Hip roof",
               "block": "Block (LOD1)", "unknown": "Roof not recognised", "complex": "Roof not recognised"}
STATUS_TITLES = {"pending": "waiting", "accepted": "accepted", "rejected": "rejected"}
CANDIDATE_COLORS = {"pending": "#f4b400", "accepted": "#3ccf6e", "rejected": "#8a8f98"}


def _rgb(hex_color: str) -> tuple[int, int, int]:
    c = QColor(hex_color)
    return c.red(), c.green(), c.blue()



def no_mesh_text(exc) -> str:
    """The reason there is no mesh to open, in the user's language."""
    from topolux import api

    known = {
        api.NO_MESH_OFF: tr("the mesh step is turned off in the project settings; turn it on and run the project"),
        api.NO_MESH_YET: tr("the project has no 3D mesh yet; it is made when the project runs with the mesh step "
                            "on"),
        api.NO_MESH_PARTS: tr("the project's mesh is made once every part of the block has finished"),
        api.NO_MESH_FILES: tr("the files of the project's 3D mesh were not found in its output folder"),
    }
    return known.get(str(exc), str(exc))

class MeshCanvas(QWidget):
    """Orbit (left drag), pan (right or middle drag), zoom to the cursor (wheel); a click emits ``clicked``."""

    clicked = Signal(float, float)

    rendered = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from topolux.view.meshlod import MeshLevels
        from topolux.view.options import ViewOptions

        self.index = None
        self.levels = MeshLevels(None)
        self.opts = ViewOptions()
        self.renderer_used = "cpu"
        self.shown = 0
        self.view = None
        self.image: QImage | None = None
        self.overlays: list[tuple[np.ndarray, bool, str]] = []  # absolute vertices, closed, colour
        self.sketch = np.zeros((0, 3))
        self.marker = None  # absolute point shown with a cross (last snap)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self._drag = None
        self._moving = False
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.setInterval(160)
        self._idle.timeout.connect(self._settle)
        self._dirty = QTimer(self)
        self._dirty.setSingleShot(True)
        self._dirty.setInterval(0)
        self._dirty.timeout.connect(self._render)

    def set_index(self, index):
        from topolux.draw3d import Viewpoint
        from topolux.view.meshlod import MeshLevels

        old = self.levels
        self.index = index
        self.levels = MeshLevels(index)
        if old.index is not None and old.index is not index:
            self._forget(old)
        self.view = Viewpoint.fit(index, yaw=20.0, pitch=50.0) if index is not None and index.n_faces else None
        self.update_view()

    def reset_view(self):
        self.set_index(self.index)

    def update_view(self):
        self._dirty.start()

    def _settle(self):
        self._moving = False
        self.update_view()

    def _forget(self, levels):
        from topolux.view import gl

        r = gl.shared() if gl._SHARED is not None else None
        if r is not None:
            for m in [levels.index, *levels._levels.values()]:
                r.forget_mesh(m)

    def _renderer(self) -> str:
        if self.opts.wanted_renderer() == "cpu":
            return "cpu"
        from topolux.view import gl

        return "gpu" if gl.shared(self.opts.gpu_memory_mb) is not None else "cpu"

    def mesh_for(self, renderer: str):
        """The mesh drawn now: the full one, or a simplified one while moving or above the face budget."""
        if not self.opts.lod:
            return self.index
        return self.levels.at_most(self.opts.faces(renderer, moving=self._moving))

    def _render(self):
        if self.view is None or self.width() < 2:
            self.image = None
            self.update()
            return
        from topolux.draw3d import render_view

        bg = _rgb(theme.colors().viewer_bg)
        renderer = self._renderer()
        mesh = self.mesh_for(renderer)
        if renderer == "gpu":
            from topolux.view import gl

            r = gl.shared()
            while mesh.n_faces > 1000 and r.mesh_bytes(mesh) > r.memory * 0.6:
                smaller = self.levels.at_most(mesh.n_faces // 2)
                if smaller is mesh or smaller.n_faces >= mesh.n_faces:
                    break
                mesh = smaller
            w, h = max(self.width(), 2), max(self.height(), 2)
            v = self.view
            try:
                self.image = r.render_mesh(mesh, v.center - mesh.offset, v.rotation(), v.focal(h), w, h,
                                           textured=self.opts.texture, shading=self.opts.shading("gpu"),
                                           background=bg, near=max(0.01, 1e-4 * v.distance))
                self.renderer_used, self.shown = "gpu", mesh.n_faces
                self.update()
                self.rendered.emit()
                return
            except Exception as exc:  # noqa: BLE001 - draw on the processor from now on
                gl.mark_failed(exc)
                mesh = self.mesh_for("cpu")
        s = 0.5 if self._moving else 1.0
        w, h = max(int(self.width() * s), 2), max(int(self.height() * s), 2)
        rgb, _, _ = render_view(mesh, self.view, w, h, background=bg, textured=self.opts.texture)
        self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.renderer_used, self.shown = "cpu", mesh.n_faces
        self.update()
        self.rendered.emit()

    # -- geometry ----------------------------------------------------------------------
    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        return self.view.project(points, self.width(), self.height())

    def eye(self) -> np.ndarray:
        return self.view.center

    def pick(self, x: float, y: float, snap: bool = True, drawings=(), corners=None):
        """(absolute point, snap kind) under the widget position, or None."""
        from topolux.draw3d.index import screen_snap

        if self.view is None:
            return None
        if snap:
            s = screen_snap(self.index, self.project, self.eye(), (x, y), SNAP_PX, drawings, corners=corners)
            if s is not None:
                return s.point, s.kind
        o, d = self.view.ray(x, y, self.width(), self.height())
        pts, face, t = self.index.raycast(o, d)
        if face[0] < 0:
            return None
        p = pts[0]
        if snap:
            reach = SNAP_PX * float(t[0]) / self.view.focal(self.height())
            s = self.index.snap(p, reach, drawings)
            if s.kind != "surface":
                return s.point, s.kind
        return p, "surface"

    # -- painting ----------------------------------------------------------------------
    def paintEvent(self, _):  # noqa: N802 - Qt naming
        p = QPainter(self)
        c = theme.colors()
        p.fillRect(self.rect(), QColor(c.viewer_bg))
        if self.image is not None:
            p.drawImage(self.rect(), self.image)
        if self.view is None:
            return
        p.setRenderHint(QPainter.Antialiasing)
        for verts, closed, color in self.overlays:
            self._polyline(p, verts, closed, QColor(color), 2.0)
        if len(self.sketch):
            self._polyline(p, self.sketch, False, QColor(c.warn), 2.5, dots=True)
        if self.marker is not None:
            xy, z = self.project(self.marker)
            if z[0] > 0 and np.isfinite(xy[0]).all():
                pen = QPen(QColor(c.accent))
                pen.setWidthF(2.0)
                p.setPen(pen)
                x, y = float(xy[0, 0]), float(xy[0, 1])
                p.drawEllipse(QPointF(x, y), 7, 7)

    def _polyline(self, p: QPainter, verts, closed, color, width, dots=False):
        v = np.asarray(verts, float)
        if v.ndim != 2 or v.shape[1] < 3 or not len(v):
            return
        xy, z = self.project(v[:, :3])
        ok = (z > 0) & np.isfinite(xy).all(axis=1)
        pen = QPen(color)
        pen.setWidthF(width)
        p.setPen(pen)
        n = len(v)
        segs = range(n if closed and n > 2 else n - 1)
        for k in segs:
            a, b = k, (k + 1) % n
            if ok[a] and ok[b]:
                p.drawLine(QPointF(*xy[a]), QPointF(*xy[b]))
        if dots or n == 1:
            p.setBrush(color)
            for k in np.flatnonzero(ok):
                p.drawEllipse(QPointF(*xy[k]), 3.5, 3.5)
            p.setBrush(Qt.NoBrush)

    # -- mouse -------------------------------------------------------------------------
    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self.update_view()

    def mousePressEvent(self, ev):  # noqa: N802
        if self.view is None:
            return
        v = self.view
        self._drag = (ev.button(), ev.position(), v.yaw, v.pitch, np.array(v.target, float))

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._drag is None or self.view is None:
            return
        btn, start, yaw, pitch, target = self._drag
        d = ev.position() - start
        if d.manhattanLength() < 3 and not self._moving:
            return
        self._moving = True
        v = self.view
        if btn == Qt.LeftButton:
            v.yaw, v.pitch = yaw, pitch
            v.orbit(-d.x() * 0.3, d.y() * 0.3)
        else:
            v.target = target
            v.pan(d.x(), d.y(), self.width(), self.height())
        self._idle.start()
        self.update_view()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if (ev.position() - drag[1]).manhattanLength() < 4 and ev.button() == Qt.LeftButton:
            self._moving = False
            self.clicked.emit(float(ev.position().x()), float(ev.position().y()))
        else:
            self._idle.start()

    def wheelEvent(self, ev):  # noqa: N802
        if self.view is None:
            return
        f = 0.85 if ev.angleDelta().y() > 0 else 1 / 0.85
        o, d = self.view.ray(ev.position().x(), ev.position().y(), self.width(), self.height())
        pts, face, _ = self.index.raycast(o, d)
        self.view.zoom(f, toward=pts[0] if face[0] >= 0 else None)
        self._moving = True
        self._idle.start()
        self.update_view()


class DrawPage(QWidget):
    """3D drawing on the mesh and the photos into the project's vector layers."""

    drawings_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.project = None
        self.outputs: dict = {}
        self.rays = None
        self.corners = None
        self.points: list[np.ndarray] = []
        self.photo_name = None
        self._loaded = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.setSpacing(10)
        bar = QHBoxLayout()
        bar.addWidget(label(tr("3D drawing"), "title"))
        bar.addSpacing(16)
        self.region = QComboBox()
        self.region.addItem(tr("Whole mesh"), "all")
        self.region.addItem(tr("Processing area"), "boundary")
        self.region.addItem(tr("Area in view"), "view")
        self.region.setToolTip(tr("Which part of the mesh to open; a smaller part turns faster"))
        bar.addWidget(self.region)
        bar.addWidget(button(tr("Open"), "flat", "cube", self.load_mesh))
        bar.addSpacing(16)
        bar.addWidget(label(tr("Layer"), "muted"))
        self.layer = QComboBox()
        self.layer.setMinimumWidth(160)
        self.layer.currentIndexChanged.connect(lambda _=0: self._update_info())
        bar.addWidget(self.layer)
        bar.addWidget(button(tr("Cadastre layers"), "flat", "layers", self.add_template,
                             tip=tr("Add building, parcel, wall, fence, road and point layers")))
        bar.addStretch(1)
        from topolux.gui import view_options as vopts

        self.opts = vopts.load()
        self.options_btn, self.options = vopts.options_button(self.opts, mesh=True)
        self.options.changed.connect(self._options_changed)
        bar.addWidget(self.options_btn)
        bar.addWidget(button(tr("Reset view"), "flat", "fit", lambda: self.canvas.reset_view()))
        outer.addLayout(bar)

        tools = QHBoxLayout()
        self.tool = QComboBox()
        self.tool.addItem(tr("Draw by clicks"), "draw")
        self.tool.addItem(tr("Rectangle (edge + width)"), "rect")
        self.tool.currentIndexChanged.connect(lambda _=0: self.cancel())
        tools.addWidget(self.tool)
        self.snap = QCheckBox(tr("Snap"))
        self.snap.setChecked(True)
        self.snap.setToolTip(tr("Snap to drawn vertices, mesh corners and edges near the click"))
        self.right = QCheckBox(tr("Right angle"))
        self.right.setToolTip(tr("Each new corner makes a right angle with the last edge"))
        self.square = QCheckBox(tr("Square corners on finish"))
        self.share = QCheckBox(tr("Shared walls"))
        self.share.setToolTip(tr("Corners near a neighbouring polygon of the layer take its corner"))
        for w in (self.snap, self.right, self.square, self.share):
            tools.addWidget(w)
        tools.addSpacing(12)
        tools.addWidget(label(tr("Heights"), "muted"))
        self.heights = QComboBox()
        self.heights.addItem(tr("From the mesh"), "")
        self.heights.addItem("DSM", "dsm")
        self.heights.addItem(tr("DTM (ground)"), "dtm")
        tools.addWidget(self.heights)
        tools.addStretch(1)
        outer.addLayout(tools)

        self.stack = QStackedLayout()
        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addStretch(1)
        self.empty_text = label(tr("3D drawing opens once the 3D mesh is ready."), "muted")
        self.empty_text.setAlignment(Qt.AlignCenter)
        el.addWidget(self.empty_text)
        el.addStretch(1)
        split = QSplitter(Qt.Horizontal)
        self.canvas = MeshCanvas()
        self.canvas.clicked.connect(self._canvas_click)
        self.canvas.opts = self.opts
        self.canvas.rendered.connect(self._mesh_info)
        split.addWidget(self.canvas)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(label(tr("Photos that see the last point"), "muted"))
        self.photos = QListWidget()
        self.photos.setMaximumHeight(130)
        self.photos.currentRowChanged.connect(self._photo_chosen)
        sl.addWidget(self.photos)
        from topolux.gui.control_page import MarkView

        self.photo = MarkView()
        self.photo.placed.connect(self._photo_click)
        self.sketch_item = QGraphicsPathItem()
        self.photo.scene().addItem(self.sketch_item)
        sl.addWidget(self.photo, 1)
        self.side_tabs = QTabWidget()
        self.side_tabs.addTab(side, tr("Photos"))
        self.side_tabs.addTab(self._building_panel(), tr("Buildings"))
        split.addWidget(self.side_tabs)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(split)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(holder)
        outer.addLayout(self.stack, 1)

        row = QHBoxLayout()
        self.text = label("", None, selectable=True)
        row.addWidget(self.text, 1)
        self.undo_btn = button(tr("Undo point"), "flat", "back", self.undo)
        self.cancel_btn = button(tr("Cancel"), "flat", "x", self.cancel)
        self.finish_btn = button(tr("Finish"), "flat", "check", self.finish)
        for b in (self.undo_btn, self.cancel_btn, self.finish_btn):
            row.addWidget(b)
        outer.addLayout(row)
        self.info = label("", "muted")
        outer.addWidget(self.info)
        self._update_info()

    def _building_panel(self) -> QWidget:
        """Building candidates: find, look over, accept or reject, write LOD2."""
        w = QWidget()
        bl = QVBoxLayout(w)
        bl.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(button(tr("Find buildings"), "flat", "search", self.find_buildings,
                             tip=tr("Footprints from the DSM, DTM and classes; facade points from oblique "
                                    "photos move each edge onto its wall")))
        row.addStretch(1)
        bl.addLayout(row)
        self.cands = QListWidget()
        self.cands.currentRowChanged.connect(self._candidate_chosen)
        bl.addWidget(self.cands, 1)
        self.cand_text = label("", "muted", selectable=True)
        self.cand_text.setWordWrap(True)
        bl.addWidget(self.cand_text)
        row = QHBoxLayout()
        self.accept_btn = button(tr("Accept"), "flat", "check", self.accept_candidate)
        self.reject_btn = button(tr("Reject"), "flat", "x", self.reject_candidate)
        row.addWidget(self.accept_btn)
        row.addWidget(self.reject_btn)
        row.addStretch(1)
        bl.addLayout(row)
        row = QHBoxLayout()
        self.min_score = QDoubleSpinBox()
        self.min_score.setRange(0.0, 1.0)
        self.min_score.setSingleStep(0.05)
        self.min_score.setDecimals(2)
        self.min_score.setValue(0.9)
        row.addWidget(button(tr("Accept all with score at least"), "flat", "check", self.accept_all))
        row.addWidget(self.min_score)
        row.addStretch(1)
        bl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(button(tr("Write LOD2"), "flat", "file", self.export_buildings,
                             tip=tr("Accepted buildings to CityJSON, OBJ or 3D DXF")))
        row.addStretch(1)
        bl.addLayout(row)
        return w

    # -- building candidates -------------------------------------------------------------
    def _candidates(self):
        return self.project.building_candidates() if self.project is not None else None

    def _fill_candidates(self, select: int | None = None):
        store = self._candidates()
        cur = select if select is not None else self._current_candidate()
        self.cands.blockSignals(True)
        self.cands.clear()
        items = sorted(store or [], key=lambda c: ({"pending": 0, "accepted": 1, "rejected": 2}[c.status], -c.score))
        for c in items:
            walls = c.props.get("wall_edges", 0)
            text = (f"#{c.id}  {c.score:.2f}  {number(round(c.props.get('area', 0)))} m²  "
                    f"{tr(ROOF_TITLES.get(c.roof_type, 'Roof not recognised'))}  "
                    + tr("walls {a}/{b}", a=walls, b=len(c.ring)) + f"  ·  {tr(STATUS_TITLES[c.status])}")
            it = QListWidgetItem(text)
            it.setData(Qt.UserRole, c.id)
            it.setForeground(QColor(CANDIDATE_COLORS[c.status]))
            self.cands.addItem(it)
        self.cands.blockSignals(False)
        row = next((i for i in range(self.cands.count()) if self.cands.item(i).data(Qt.UserRole) == cur), -1)
        if row < 0 and self.cands.count():
            row = 0
        self.cands.setCurrentRow(row)
        self._candidate_chosen(row)

    def _current_candidate(self) -> int | None:
        it = self.cands.currentItem()
        return None if it is None else int(it.data(Qt.UserRole))

    def _candidate_chosen(self, row: int):
        cid = self._current_candidate()
        ok = cid is not None
        self.accept_btn.setEnabled(ok)
        self.reject_btn.setEnabled(ok)
        if not ok:
            self.cand_text.setText(tr("No candidates yet. Find buildings to start.") if self.project else "")
            self._refresh_overlays()
            return
        c = self._candidates().get(cid)
        p = c.props
        lines = [tr("Height {h} m, eaves {e} m above the ground, LOD{lod}", h=number(round(c.height, 1)),
                    e=number(round(p.get("eave", 0) - p.get("ground", 0), 1)), lod=c.lod)]
        over = [o for o in p.get("overhang", []) if o is not None]
        if over:
            lines.append(tr("Eaves taken off: {m} m on average", m=number(round(float(np.mean(over)), 2))))
        if p.get("wall_edges", 0) < len(c.ring):
            lines.append(tr("{n} edges follow the roof outline (no facade points); check them",
                            n=len(c.ring) - p.get("wall_edges", 0)))
        if c.lod != "2.2":
            lines.append(tr("Roof shape not recognised: drawn as a block"))
        self.cand_text.setText("\n".join(lines))
        self._refresh_overlays()

    def find_buildings(self):
        from PySide6.QtWidgets import QApplication

        if self.project is None:
            return
        mode = self.region.currentData()
        region = "boundary" if mode == "boundary" else (self._view_window() if mode == "view" and
                                                        self.canvas.index is not None else None)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            new = self.project.extract_buildings(region)
        except Exception as exc:  # noqa: BLE001
            self.text.setText(tr("Could not find buildings: {e}", e=exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.text.setText(tr("{n} new building candidates", n=len(new)))
        self._fill_candidates(new[0].id if new else None)

    def _accept_layer(self) -> str | None:
        name = self.layer.currentData()
        return name if name is not None and self._geometry() == "Polygon" else None

    def accept_candidate(self):
        cid = self._current_candidate()
        if cid is None:
            return
        layer = self._accept_layer()
        self.project.accept_buildings([cid], layer=layer)
        self._after_accept(layer)

    def accept_all(self):
        layer = self._accept_layer()
        feats = self.project.accept_buildings(min_score=self.min_score.value(), layer=layer)
        self._after_accept(layer)
        self.text.setText(tr("{n} buildings accepted", n=len(feats)))

    def _after_accept(self, layer):
        self._fill_layers(layer)
        if layer is None:  # the building layer may be new: select it
            names = {n.lower(): n for n in self.project.vectors().names()}
            pick = names.get("building") or names.get("bina")
            self._fill_layers(pick)
        self._fill_candidates()
        self.drawings_changed.emit()

    def reject_candidate(self):
        cid = self._current_candidate()
        if cid is None:
            return
        self.project.reject_buildings([cid])
        self._fill_candidates()

    def export_buildings(self, path=None):
        from PySide6.QtWidgets import QFileDialog

        if self.project is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, tr("Write LOD2"), "buildings.json",
                                                  "CityJSON (*.json);;OBJ (*.obj);;DXF (*.dxf)")
            if not path:
                return None
        try:
            out = self.project.export_buildings(path)
        except Exception as exc:  # noqa: BLE001
            self.text.setText(tr("Could not write the buildings: {e}", e=exc))
            return None
        self.text.setText(tr("Written: {f}", f=str(out)))
        return out

    # -- data --------------------------------------------------------------------------
    def set_outputs(self, outputs: dict, active: bool = False, project=None):
        self.project = project
        self.outputs = outputs
        mesh = outputs.get("mesh") or outputs.get("mesh_ply")
        self.stack.setCurrentIndex(1 if mesh is not None and project is not None else 0)
        if mesh is None or project is None:
            self.canvas.set_index(None)
            self._loaded = None
            return
        self._fill_layers()
        self._fill_candidates()
        key = (str(mesh), mesh.stat().st_mtime_ns if mesh.exists() else 0)
        if self._loaded is not None and self._loaded[0] != key:
            self._loaded = None
        if active:
            self.ensure_loaded()

    def ensure_loaded(self):
        if self._loaded is None and self.project is not None and self.stack.currentIndex() == 1:
            self.load_mesh()

    def load_mesh(self):
        from PySide6.QtWidgets import QApplication

        if self.project is None:
            return
        mode = self.region.currentData()
        region = None
        if mode == "boundary":
            region = "boundary"
        elif mode == "view" and self.canvas.view is not None:
            region = self._view_window()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            index = self.project.mesh_index(region)
            try:
                recon, _ = self.project._frame()
                from topolux.draw3d import PhotoRays

                self.rays = PhotoRays(recon, index)
            except Exception:  # noqa: BLE001 - no oriented photos: drawing on the mesh only
                self.rays = None
            self.corners = index.corners()
        except Exception as exc:  # noqa: BLE001
            self.info.setText(tr("Could not open the mesh: {e}", e=no_mesh_text(exc)))
            return
        finally:
            QApplication.restoreOverrideCursor()
        mesh = self.outputs.get("mesh") or self.outputs.get("mesh_ply")
        self._loaded = ((str(mesh), mesh.stat().st_mtime_ns), mode)
        self.canvas.set_index(index)
        self.cancel()
        self._refresh_overlays()
        self._mesh_info()

    def _options_changed(self, opts):
        self.opts = opts
        self.canvas.opts = opts
        self.canvas.update_view()

    def _mesh_info(self):
        index = self.canvas.index
        if index is None:
            return
        parts = [tr("{n} faces", n=number(index.n_faces))]
        c = self.canvas
        if c.shown and c.shown != index.n_faces:
            parts.append(tr("{m} drawn", m=number(c.shown)))
        parts.append(tr("graphics card") if c.renderer_used == "gpu" else tr("processor"))
        if getattr(self, "rays", None) is None:
            parts.append(tr("no oriented photos"))
        self.info.setText("  ·  ".join(parts))

    def _view_window(self):
        """Box around what the view shows (where the view rays meet the mesh)."""
        w, h = self.canvas.width(), self.canvas.height()
        xs, ys = np.meshgrid(np.linspace(0, w, 9), np.linspace(0, h, 7))
        O, D = [], []  # noqa: E741
        for x, y in zip(xs.ravel(), ys.ravel()):
            o, d = self.canvas.view.ray(x, y, w, h)
            O.append(o)
            D.append(d)
        pts, face, _ = self.canvas.index.raycast(np.array(O), np.array(D))
        pts = pts[face >= 0]
        if len(pts) < 3:
            return None
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    def _fill_layers(self, select: str | None = None):
        cur = select or self.layer.currentData()
        self.layer.blockSignals(True)
        self.layer.clear()
        if self.project is not None:
            for ly in self.project.vectors():
                self.layer.addItem(f"{ly.name}  ({tr(GEOMETRY[ly.geometry])})", ly.name)
        i = self.layer.findData(cur)
        self.layer.setCurrentIndex(max(i, 0))
        self.layer.blockSignals(False)
        self._update_info()

    def add_template(self):
        if self.project is None:
            return
        added = self.project.add_cadastre_layers("tr" if language() == "tr" else "en")
        self._fill_layers(added[0] if added else None)
        self.text.setText(tr("Added layers: {names}", names=", ".join(added)) if added
                          else tr("The cadastre layers are already there."))
        self.drawings_changed.emit()

    def _refresh_overlays(self):
        if self.project is None:
            return
        out = []
        for ly in self.project.vectors():
            for f in ly.features:
                for part in f.parts:
                    if part.shape[1] >= 3 and np.isfinite(part[:, 2]).all():
                        out.append((part, ly.geometry == "Polygon", ly.color))
        cur = self._current_candidate() if hasattr(self, "cands") else None
        for c in self._candidates() or []:
            if c.status == "accepted" and c.id != cur:
                continue  # it is on its layer now
            color = "#ffffff" if c.id == cur else CANDIDATE_COLORS[c.status]
            if c.status == "rejected" and c.id != cur:
                continue
            out.append((c.ring, True, color))
            for kind, ring in c.faces:
                if kind == "roof":
                    out.append((ring, True, color))
        self.canvas.overlays = out
        self.canvas.update()

    def _geometry(self) -> str | None:
        name = self.layer.currentData()
        if self.project is None or name is None:
            return None
        return self.project.vectors().layer(name).geometry

    # -- drawing -----------------------------------------------------------------------
    def _drawings(self):
        return self.project.drawings() + ([(np.array(self.points), False)] if self.points else [])

    def _canvas_click(self, x, y):
        if self.canvas.index is None or self.project is None:
            return
        hit = self.canvas.pick(x, y, self.snap.isChecked(), self._drawings(), self.corners)
        if hit is None:
            self.text.setText(tr("Nothing of the mesh under the click."))
            return
        self.add_point(*hit)

    def _photo_click(self, u, v):
        if self.rays is None or self.photo_name is None:
            return
        pick = self.rays.pick(self.photo_name, u, v, snap_px=SNAP_PX if self.snap.isChecked() else 0.0,
                              drawings=self._drawings(), corners=self.corners)
        if pick is None:
            self.text.setText(tr("Nothing of the mesh under the click."))
            return
        self.add_point(pick.point, pick.kind, keep_photo=True)

    def add_point(self, p, kind: str = "surface", keep_photo: bool = False):
        """Add a vertex (absolute) to the drawing; locks are applied here."""
        from topolux.draw3d import tools

        geom = self._geometry()
        if geom is None:
            self.text.setText(tr("Add a layer first (Cadastre layers, or on the Map page)."))
            return
        p = np.asarray(p, float).copy()
        if self.right.isChecked() and len(self.points) >= 2 and kind not in ("vertex", "corner"):
            p = tools.lock_right_angle(self.points[-2], self.points[-1], p)
        self.points.append(p)
        self.canvas.marker = p
        if geom == "Point":
            self.finish()
        elif self.tool.currentData() == "rect" and len(self.points) == 3:
            self.points = list(tools.rectangle_through(*self.points))
            self.finish()
        else:
            self._sketch_changed(kind)
        self._show_views(p, keep_photo)

    def undo(self):
        if self.points:
            self.points.pop()
        self._sketch_changed()

    def cancel(self):
        self.points = []
        self._sketch_changed()

    def finish(self):
        geom = self._geometry()
        need = {"Point": 1, "LineString": 2, "Polygon": 3}.get(geom, 99)
        if len(self.points) < need:
            self.text.setText(tr("This needs at least {n} points.", n=need))
            return None
        name = self.layer.currentData()
        try:
            f = self.project.draw(name, np.array(self.points), {}, square=self.square.isChecked(),
                                  share=0.3 if self.share.isChecked() else 0.0,
                                  height=self.heights.currentData() or None)
        except Exception as exc:  # noqa: BLE001
            self.text.setText(str(exc))
            return None
        self.points = []
        self._sketch_changed()
        self._refresh_overlays()
        self.text.setText(tr("Added to {layer}: {n} points.", layer=name, n=len(f.parts[0])))
        self.drawings_changed.emit()
        return f

    def keyPressEvent(self, ev):  # noqa: N802
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.finish()
        elif ev.key() == Qt.Key_Escape:
            self.cancel()
        elif ev.key() == Qt.Key_Backspace:
            self.undo()
        else:
            super().keyPressEvent(ev)

    def _sketch_changed(self, kind: str | None = None):
        self.canvas.sketch = np.array(self.points).reshape(-1, 3)
        if not self.points:
            self.canvas.marker = None
        self.canvas.update()
        self._draw_sketch_in_photo()
        self._update_info(kind)

    def _update_info(self, kind: str | None = None):
        n = len(self.points)
        self.undo_btn.setEnabled(n > 0)
        self.cancel_btn.setEnabled(n > 0)
        self.finish_btn.setEnabled(n > 0)
        if n:
            p = self.points[-1]
            snap = {"vertex": tr("on a drawn point"), "corner": tr("on a mesh corner"), "edge": tr("on a drawn line"),
                    "mesh_edge": tr("on a mesh edge")}.get(kind or "", "")
            self.text.setText(f"{n}.  X {number(p[0], 3)}   Y {number(p[1], 3)}   Z {number(p[2], 3)}"
                              + (f"   ({snap})" if snap else ""))
        elif self.layer.count() == 0:
            self.text.setText(tr("Add a layer first (Cadastre layers, or on the Map page)."))
        else:
            self.text.setText(tr("Click on the mesh or in a photo to place a point; Enter finishes."))

    # -- photos ------------------------------------------------------------------------
    def _show_views(self, p, keep_photo: bool = False):
        if self.rays is None:
            return
        views = self.rays.views(p)
        self._views = views
        self.photos.blockSignals(True)
        self.photos.clear()
        for v in views[:30]:
            it = QListWidgetItem(f"{v.name}   {number(v.distance, 1)} m   {number(v.angle)}°")
            self.photos.addItem(it)
        keep = next((k for k, v in enumerate(views[:30]) if v.name == self.photo_name), None) if keep_photo else None
        self.photos.setCurrentRow(keep if keep is not None else (0 if views else -1))
        self.photos.blockSignals(False)
        self._photo_chosen(self.photos.currentRow(), zoom=not keep_photo)

    def _photo_chosen(self, row: int, zoom: bool = True):
        views = getattr(self, "_views", [])
        if not (0 <= row < len(views)):
            return
        v = views[row]
        if v.name != self.photo_name:
            from topolux.gui.control_page import load_image
            from topolux.stages._util import image_root

            img = load_image(image_root(self.project.config) / v.name)
            if not self.photo.show_image(img):
                self.text.setText(tr("Could not read {f}", f=v.name))
                return
            self.photo_name = v.name
            zoom = True
        self.photo.set_marks((v.u, v.v), None)
        if zoom:
            self.photo.zoom_to((v.u, v.v))
        self._draw_sketch_in_photo()

    def _draw_sketch_in_photo(self):
        path = QPainterPath()
        if self.rays is not None and self.photo_name is not None and len(self.points) >= 2:
            uv, z = self.rays.project(self.photo_name, np.array(self.points))
            first = True
            for (u, v), zz in zip(uv, z):
                if not (zz > 0 and math.isfinite(u) and math.isfinite(v)):
                    first = True
                    continue
                (path.moveTo if first else path.lineTo)(float(u), float(v))
                first = False
        pen = QPen(QColor(theme.colors().warn))
        pen.setWidthF(2.0)
        pen.setCosmetic(True)
        self.sketch_item.setPen(pen)
        self.sketch_item.setPath(path)
        self.sketch_item.setZValue(8)
