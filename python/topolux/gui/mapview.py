"""2D map page: orthomosaic, DSM and DTM with pan, zoom, coordinates and heights under the cursor.

The overview comes from the preview PNG next to each GeoTIFF; when you zoom
in past it, the visible window is read from the GeoTIFF in the background.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import data, theme
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import button, label

_RAMP = np.array([
    [0.00, 40, 90, 160], [0.20, 60, 150, 120], [0.45, 170, 200, 110],
    [0.70, 200, 160, 90], [0.88, 150, 110, 80], [1.00, 245, 245, 245],
])


def colorize(a: np.ndarray, lo: float, hi: float, res: float, nodata=None) -> np.ndarray:
    """RGBA of a height window: the colour ramp of the previews times a hillshade."""
    g = a.astype(np.float64)
    valid = np.isfinite(g)
    if nodata is not None:
        valid &= g != nodata
    t = np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)
    t = np.where(valid, t, 0)
    rgb = np.stack([np.interp(t, _RAMP[:, 0], _RAMP[:, c]) for c in (1, 2, 3)], axis=-1)
    filled = np.where(valid, g, np.nanmedian(g[valid]) if valid.any() else 0)
    if min(g.shape) > 2:
        gy, gx = np.gradient(filled, res)
        slope = np.arctan(np.hypot(gx, gy))
        aspect = np.arctan2(-gx, gy)
        az, alt = np.deg2rad(315), np.deg2rad(45)
        shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
        rgb = rgb * (0.55 + 0.45 * np.clip(shade, 0, 1))[..., None]
    out = np.zeros(g.shape + (4,), np.uint8)
    out[..., :3] = np.clip(rgb, 0, 255)
    out[..., 3] = np.where(valid, 255, 0)
    return out


def to_qimage(rgba: np.ndarray) -> QImage:
    rgba = np.ascontiguousarray(rgba)
    h, w = rgba.shape[:2]
    fmt = QImage.Format_RGBA8888 if rgba.shape[2] == 4 else QImage.Format_RGB888
    img = QImage(rgba.data, w, h, rgba.strides[0], fmt)
    return img.copy()


class _Raster:
    def __init__(self, layer: data.RasterLayer):
        from topolux.raster.geotiff import GeoTiffReader

        self.layer = layer
        self.reader = GeoTiffReader(layer.tif)
        self.geo = self.reader.geo
        self.rows, self.cols, self.bands = self.reader.rows, self.reader.cols, self.reader.bands
        self.is_height = self.bands == 1 and self.reader.dtype.kind == "f"
        self.stats = data.raster_stats(layer.tif) if self.is_height else None
        self._tiles: dict = {}

    def world(self, col: float, row: float) -> tuple[float, float]:
        return self.geo.x_left + col * self.geo.res, self.geo.y_top - row * self.geo.res

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.geo.x_left) / self.geo.res, (self.geo.y_top - y) / self.geo.res

    def value(self, row: int, col: int):
        if not (0 <= row < self.rows and 0 <= col < self.cols) or not self.is_height:
            return None
        th, tw = self.reader.th, self.reader.tw
        key = (row // th, col // tw)
        tile = self._tiles.get(key)
        if tile is None:
            if len(self._tiles) > 48:
                self._tiles.pop(next(iter(self._tiles)))
            tile = self.reader.read(key[0] * th, key[1] * tw, th, tw)[..., 0]
            self._tiles[key] = tile
        v = float(tile[row % th, col % tw])
        if not math.isfinite(v) or (self.geo.nodata is not None and v == self.geo.nodata):
            return None
        return v

    def window_rgba(self, r0: int, c0: int, rows: int, cols: int, step: int) -> np.ndarray:
        a = self.reader.read(r0, c0, rows, cols)[::step, ::step]
        if self.is_height:
            lo, hi = self.stats or (float(np.nanmin(a)), float(np.nanmax(a)))
            return colorize(a[..., 0], lo, hi, self.geo.res * step, self.geo.nodata)
        if a.dtype != np.uint8:
            return None
        if a.shape[2] == 3:
            return np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], axis=2)
        if a.shape[2] >= 4:
            return a[..., :4]
        g = a[..., :1]
        return np.concatenate([g, g, g, np.full_like(g, 255)], axis=2)


# measuring and drawing tools: vertices needed, and whether the shape is a closed ring
SKETCH_MIN = {"point": 1, "distance": 2, "profile": 2, "sections": 2, "area": 3, "volume": 3, "line": 2,
              "polygon": 3}
SKETCH_CLOSED = {"area", "volume", "polygon"}
HANDLE_PX = 8.0  # how near (screen pixels) the mouse must be to grab a vertex or an edge


def _pen(color, width: float, style=Qt.SolidLine) -> QPen:
    pen = QPen(QColor(color), width, style)
    pen.setCosmetic(True)  # the same width at every zoom
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


class MapView(QGraphicsView):
    """Pans and zooms a raster; with a measuring tool on, clicks draw a shape instead.

    While a tool is on: click adds a vertex, double-click or Enter finishes,
    Backspace takes the last vertex back, Esc starts again, and the right or
    middle button moves the map.
    """

    moved = Signal(float, float, object)  # x, y, value
    sketch_done = Signal(str, list)  # tool, [(x, y), ...] in map coordinates
    edit_changed = Signal(list)  # the edited shape's vertices after a move, insert or removal
    picked = Signal(float, float)  # a click on the map with no tool on (x, y)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setMouseTracking(True)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QColor(theme.colors().viewer_bg))
        self.raster: _Raster | None = None
        self.base = QGraphicsPixmapItem()
        self.base.setTransformationMode(Qt.SmoothTransformation)
        self.detail = QGraphicsPixmapItem()
        self.detail.setTransformationMode(Qt.SmoothTransformation)
        self.detail.setZValue(1)
        self.scene().addItem(self.base)
        self.scene().addItem(self.detail)
        self.overlays: dict[str, list[QGraphicsItem]] = {"cameras": [], "gcps": []}
        self._fit = True
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending = None
        self._req = 0
        self.preview_step = 1.0
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(220)
        self.debounce.timeout.connect(self._load_detail)
        self.poll = QTimer(self)
        self.poll.setInterval(60)
        self.poll.timeout.connect(self._check_detail)
        self.setFocusPolicy(Qt.StrongFocus)
        self.tool: str | None = None
        self.sketch: list[tuple[float, float]] = []
        self.hover_xy: tuple[float, float] | None = None
        self._pan = None
        self.shapes: list[dict] = []
        self._shape_items: list[QGraphicsItem] = []
        self._sketch_items: list[QGraphicsItem] = []
        self.sketch_path = QGraphicsPathItem()
        self.sketch_path.setZValue(30)
        self.scene().addItem(self.sketch_path)
        # snapping: (vertices, closed) of the shapes to snap to
        self.snapping = False
        self.snap_targets: list = []
        self.snap_px = 10.0
        self.snap_hit: str | None = None
        # vertex editing of one shape
        self.edit_pts: list[tuple[float, float]] | None = None
        self.edit_closed = False
        self._drag: int | None = None
        self._press = None

    # -- layers -----------------------------------------------------------------
    def set_layer(self, layer: data.RasterLayer | None) -> bool:
        self.detail.setPixmap(QPixmap())
        self._req += 1
        if layer is None:
            self.raster = None
            self.base.setPixmap(QPixmap())
            return False
        try:
            self.raster = _Raster(layer)
        except Exception:  # noqa: BLE001 - unreadable file: show nothing
            self.raster = None
            self.base.setPixmap(QPixmap())
            return False
        pm = QPixmap(str(layer.preview)) if layer.preview else QPixmap()
        if pm.isNull():
            step = max(1, int(math.ceil(max(self.raster.rows, self.raster.cols) / 1600)))
            rgba = self.raster.window_rgba(0, 0, self.raster.rows, self.raster.cols, step)
            pm = QPixmap.fromImage(to_qimage(rgba)) if rgba is not None else QPixmap()
        self.base.setPixmap(pm)
        if not pm.isNull():
            sx = self.raster.cols / pm.width()
            sy = self.raster.rows / pm.height()
            self.preview_step = max(sx, sy)
            self.base.setTransform(self.base.transform().fromScale(sx, sy))
        self.scene().setSceneRect(QRectF(-0.1 * self.raster.cols, -0.1 * self.raster.rows,
                                         1.2 * self.raster.cols, 1.2 * self.raster.rows))
        self._fit = True
        self.fit()
        self.sketch = []
        self._draw_sketch()
        self.set_shapes(self.shapes)
        return True

    def set_markers(self, kind: str, points: list[tuple[str, float, float, str]], visible: bool = True):
        """``points``: (name, x, y, role) in the raster CRS."""
        for it in self.overlays[kind]:
            self.scene().removeItem(it)
        self.overlays[kind] = []
        if self.raster is None:
            return
        c = theme.colors()
        for name, x, y, role in points:
            col, row = self.raster.pixel(x, y)
            if kind == "cameras":
                it = QGraphicsEllipseItem(-3.5, -3.5, 7, 7)
                it.setBrush(QColor(255, 255, 255, 200))
                it.setPen(QPen(QColor(c.nav), 1))
                it.setToolTip(name)
                items = [it]
            else:
                path = QPainterPath()
                path.addPolygon(QPolygonF([QPointF(0, -9), QPointF(8, 6), QPointF(-8, 6), QPointF(0, -9)]))
                it = QGraphicsPathItem(path)
                fill = QColor(c.warn) if role == "gcp" else QColor("#5aa9e6")
                it.setBrush(fill)
                it.setPen(QPen(QColor(0, 0, 0, 160), 1.2))
                it.setToolTip(f"{name} ({'GCP' if role == 'gcp' else tr('check point')})")
                txt = QGraphicsSimpleTextItem(name)
                f = QFont()
                f.setPointSizeF(9)
                f.setBold(True)
                txt.setFont(f)
                txt.setBrush(QBrush(QColor("white")))
                txt.setPen(QPen(QColor(0, 0, 0, 200), 0.6))
                txt.setPos(col, row)
                txt.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                txt.setTransform(txt.transform().fromTranslate(10, -8))
                txt.setZValue(11)
                items = [it, txt]
            it.setPos(col, row)
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            it.setZValue(10)
            for i in items:
                i.setVisible(visible)
                self.scene().addItem(i)
            self.overlays[kind] += items

    def show_markers(self, kind: str, on: bool):
        for it in self.overlays[kind]:
            it.setVisible(on)

    # -- measuring ----------------------------------------------------------------
    def set_tool(self, tool: str | None) -> None:
        """Turn a measuring or drawing tool on (``point``, ``distance``, ``line``, ``polygon`` ...) or off (None)."""
        if tool is not None and tool not in SKETCH_MIN:
            raise ValueError(f"unknown tool {tool!r}")
        if tool is not None:
            self.edit_pts = None
        self.tool = tool
        self.sketch = []
        self._grab_mode()
        self._draw_sketch()

    def _grab_mode(self):
        busy = self.tool is not None or self.edit_pts is not None
        self.setDragMode(QGraphicsView.NoDrag if busy else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if busy else Qt.OpenHandCursor)

    # -- snapping -------------------------------------------------------------------
    def map_per_px(self) -> float:
        """Map units per screen pixel at the current zoom."""
        if self.raster is None:
            return 1.0
        return self.raster.geo.res / max(abs(self.transform().m11()), 1e-12)

    def snapped(self, x: float, y: float) -> tuple[float, float]:
        """(x, y) moved onto the nearest vertex or edge in reach when snapping is on."""
        self.snap_hit = None
        if not self.snapping:
            return x, y
        from topolux.digitize import snap

        targets = list(self.snap_targets)
        if self.tool is not None and self.sketch:  # the shape being drawn: close a ring on its first vertex
            targets.append((np.asarray(self.sketch, float), False))
        hit = snap(x, y, self.snap_px * self.map_per_px(), targets)
        if hit is None:
            return x, y
        self.snap_hit = hit[2]
        return hit[0], hit[1]

    # -- editing vertices -----------------------------------------------------------
    def begin_edit(self, pts, closed: bool) -> None:
        """Show the vertices of a shape as handles: drag one to move it, click an edge to add one,
        right-click a vertex to remove it. ``edit_changed`` carries the new vertices."""
        self.tool = None
        self.sketch = []
        self.edit_pts = [(float(p[0]), float(p[1])) for p in pts]
        self.edit_closed = bool(closed)
        self._drag = None
        self._grab_mode()
        self._draw_sketch()

    def end_edit(self) -> None:
        self.edit_pts = None
        self._drag = None
        self._grab_mode()
        self._draw_sketch()

    def _edit_min(self) -> int:
        return 3 if self.edit_closed else (1 if len(self.edit_pts or ()) == 1 else 2)

    def move_vertex(self, i: int, x: float, y: float, emit: bool = True) -> None:
        self.edit_pts[i] = (float(x), float(y))
        self._draw_sketch()
        if emit:
            self.edit_changed.emit(list(self.edit_pts))

    def insert_vertex(self, i: int, x: float, y: float, emit: bool = True) -> None:
        """Put a new vertex before vertex ``i`` (``len``: after the last)."""
        self.edit_pts.insert(i, (float(x), float(y)))
        self._draw_sketch()
        if emit:
            self.edit_changed.emit(list(self.edit_pts))

    def remove_vertex(self, i: int) -> bool:
        if self.edit_pts is None or len(self.edit_pts) <= self._edit_min():
            return False
        self.edit_pts.pop(i)
        self._draw_sketch()
        self.edit_changed.emit(list(self.edit_pts))
        return True

    def _near_vertex(self, x: float, y: float) -> int | None:
        pts = np.asarray(self.edit_pts, float)
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        i = int(np.argmin(d))
        return i if d[i] <= HANDLE_PX * self.map_per_px() else None

    def _near_edge(self, x: float, y: float) -> tuple[int, float, float] | None:
        """(index to insert at, x, y) of the nearest point on an edge in reach."""
        pts = np.asarray(self.edit_pts, float)
        if len(pts) < 2:
            return None
        a = pts if self.edit_closed else pts[:-1]
        b = np.roll(pts, -1, axis=0) if self.edit_closed else pts[1:]
        ab = b - a
        ll = (ab ** 2).sum(axis=1)
        t = np.clip(((np.array([x, y]) - a) * ab).sum(axis=1) / np.where(ll > 0, ll, 1.0), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.hypot(q[:, 0] - x, q[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] > HANDLE_PX * self.map_per_px():
            return None
        return j + 1, float(q[j, 0]), float(q[j, 1])

    def add_vertex(self, x: float, y: float) -> None:
        if self.tool is None:
            return
        if self.sketch and math.hypot(x - self.sketch[-1][0], y - self.sketch[-1][1]) < 1e-9:
            return
        self.sketch.append((float(x), float(y)))
        self.hover_xy = None
        if self.tool == "point":
            self.finish_sketch()
        else:
            self._draw_sketch()

    def undo_vertex(self) -> None:
        if self.sketch:
            self.sketch.pop()
            self._draw_sketch()

    def cancel_sketch(self) -> None:
        self.sketch = []
        self._draw_sketch()

    def finish_sketch(self) -> bool:
        """Hand the shape to whoever measures it (``sketch_done``) when it has enough vertices."""
        if self.tool is None or len(self.sketch) < SKETCH_MIN[self.tool]:
            return False
        pts, tool = list(self.sketch), self.tool
        self.sketch = []
        self._draw_sketch()
        self.sketch_done.emit(tool, pts)
        return True

    def _scene_pts(self, pts) -> list[QPointF]:
        r = self.raster
        return [QPointF(*r.pixel(x, y)) for x, y in pts] if r is not None else []

    def _draw_sketch(self) -> None:
        for it in self._sketch_items:
            self.scene().removeItem(it)
        self._sketch_items = []
        path = QPainterPath()
        editing = self.edit_pts is not None
        pts = self._scene_pts(self.edit_pts if editing else self.sketch)
        closed = self.edit_closed if editing else self.tool in SKETCH_CLOSED
        if pts:
            path.moveTo(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            if self.hover_xy is not None and not editing:
                path.lineTo(self._scene_pts([self.hover_xy])[0])
            if closed and len(pts) >= 2:
                path.lineTo(pts[0])
        c = theme.colors()
        col = c.accent if editing else c.warn
        self.sketch_path.setPen(_pen(col, 2.2, Qt.SolidLine if editing else Qt.DashLine))
        self.sketch_path.setPath(path)
        for q in pts:
            it = QGraphicsRectItem(-4.5, -4.5, 9, 9) if editing else QGraphicsEllipseItem(-4, -4, 8, 8)
            it.setBrush(QColor("white") if editing else QColor(col))
            it.setPen(QPen(QColor(col) if editing else QColor(0, 0, 0, 180), 1.6 if editing else 1))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            it.setPos(q)
            it.setZValue(31)
            self.scene().addItem(it)
            self._sketch_items.append(it)
        if self.snap_hit and self.hover_xy is not None:  # where the next click lands
            it = QGraphicsRectItem(-7, -7, 14, 14) if self.snap_hit == "vertex" else QGraphicsEllipseItem(-6, -6, 12,
                                                                                                          12)
            it.setPen(_pen(c.accent, 2.0))
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            it.setPos(self._scene_pts([self.hover_xy])[0])
            it.setZValue(32)
            self.scene().addItem(it)
            self._sketch_items.append(it)

    def set_shapes(self, shapes: list[dict]) -> None:
        """Draw saved measurements: dicts with kind, coords (map x, y), label, chosen and extra lines."""
        self.shapes = list(shapes)
        for it in self._shape_items:
            self.scene().removeItem(it)
        self._shape_items = []
        if self.raster is None:
            return
        c = theme.colors()
        for sh in self.shapes:
            chosen = bool(sh.get("chosen"))
            col = QColor(c.accent if chosen else sh.get("color") or "#ffffff")
            pts = self._scene_pts(np.asarray(sh["coords"], float)[:, :2])
            if not pts:
                continue
            items = []
            if sh["kind"] == "point":
                it = QGraphicsEllipseItem(-5, -5, 10, 10)
                it.setBrush(col)
                it.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
                it.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                it.setPos(pts[0])
                items.append(it)
            else:
                path = QPainterPath()
                path.moveTo(pts[0])
                for q in pts[1:]:
                    path.lineTo(q)
                if sh["kind"] in SKETCH_CLOSED:
                    path.closeSubpath()
                    for hole in sh.get("holes", ()):  # drawn with the even-odd rule: holes stay open
                        hq = self._scene_pts(np.asarray(hole, float)[:, :2])
                        path.moveTo(hq[0])
                        for v in hq[1:]:
                            path.lineTo(v)
                        path.closeSubpath()
                it = QGraphicsPathItem(path)
                it.setPen(_pen(col, 3.0 if chosen else 2.0))
                if sh["kind"] in SKETCH_CLOSED:
                    fill = QColor(col)
                    fill.setAlpha(55 if chosen else 30)
                    it.setBrush(fill)
                items.append(it)
            for line, on in sh.get("extra", ()):
                q = self._scene_pts(np.asarray(line, float))
                path = QPainterPath()
                path.moveTo(q[0])
                for v in q[1:]:
                    path.lineTo(v)
                ex = QGraphicsPathItem(path)
                ex.setPen(_pen(c.warn if on else col, 2.4 if on else 1.0))
                items.append(ex)
            if sh.get("label"):
                txt = QGraphicsSimpleTextItem(str(sh["label"]))
                f = QFont()
                f.setPointSizeF(8.5)
                f.setBold(chosen)
                txt.setFont(f)
                txt.setBrush(QBrush(QColor("white")))
                txt.setPen(QPen(QColor(0, 0, 0, 200), 0.5))
                txt.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                txt.setPos(pts[0])
                txt.setTransform(txt.transform().fromTranslate(8, 4))
                items.append(txt)
            for it in items:
                it.setZValue(21 if chosen else 20)
                self.scene().addItem(it)
            self._shape_items += items

    # -- view -------------------------------------------------------------------
    def fit_all(self):
        self._fit = True
        self.fit()

    def fit(self):
        if self.raster is not None:
            self.fitInView(QRectF(0, 0, self.raster.cols, self.raster.rows), Qt.KeepAspectRatio)
            self.debounce.start()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if self._fit:
            self.fit()

    def wheelEvent(self, ev):  # noqa: N802
        self._fit = False
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        s = self.transform().m11() * f
        if self.raster is not None and (s > 16 or s * max(self.raster.cols, self.raster.rows) < 200):
            return
        self.scale(f, f)
        self.debounce.start()

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        if self.tool is not None:
            self.finish_sketch()
            return
        if self.edit_pts is not None:
            return
        self.fit_all()

    def _world_at(self, ev) -> tuple[float, float]:
        p = self.mapToScene(ev.position().toPoint())
        return self.raster.world(p.x(), p.y())

    def mousePressEvent(self, ev):  # noqa: N802
        self._press = ev.position()
        if self.tool is not None and self.raster is not None:
            self.setFocus()
            if ev.button() == Qt.LeftButton:
                self.add_vertex(*self.snapped(*self._world_at(ev)))
                return
            if ev.button() in (Qt.RightButton, Qt.MiddleButton):
                self._pan = ev.position()
                return
        if self.edit_pts is not None and self.raster is not None:
            self.setFocus()
            x, y = self._world_at(ev)
            i = self._near_vertex(x, y)
            if ev.button() == Qt.LeftButton:
                if i is None:
                    hit = self._near_edge(x, y)
                    if hit is not None:
                        self.insert_vertex(hit[0], hit[1], hit[2], emit=False)
                        i = hit[0]
                self._drag = i
                if i is None:
                    self._pan = ev.position()
                return
            if ev.button() == Qt.RightButton and i is not None:
                self.remove_vertex(i)
                return
            self._pan = ev.position()
            return
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):  # noqa: N802
        if self._drag is not None:
            self._drag = None
            self.edit_changed.emit(list(self.edit_pts))
            return
        if self._pan is not None:
            self._pan = None
            self.debounce.start()
            return
        super().mouseReleaseEvent(ev)
        self.debounce.start()
        press, self._press = self._press, None
        if (self.tool is None and self.edit_pts is None and self.raster is not None and press is not None
                and ev.button() == Qt.LeftButton and (ev.position() - press).manhattanLength() < 4):
            self.picked.emit(*self._world_at(ev))

    def keyPressEvent(self, ev):  # noqa: N802
        if self.edit_pts is not None and ev.key() == Qt.Key_Escape:
            self.end_edit()
            return
        if self.tool is not None:
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.finish_sketch()
                return
            if ev.key() == Qt.Key_Backspace:
                self.undo_vertex()
                return
            if ev.key() == Qt.Key_Escape:
                self.cancel_sketch()
                return
        super().keyPressEvent(ev)

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._pan is not None:
            d = ev.position() - self._pan
            self._pan = ev.position()
            self._fit = False
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        super().mouseMoveEvent(ev)
        if self.raster is None:
            return
        p = self.mapToScene(ev.position().toPoint())
        x, y = self.raster.world(p.x(), p.y())
        if self._drag is not None:
            self.hover_xy = self.snapped(x, y)
            self.move_vertex(self._drag, *self.hover_xy, emit=False)
        elif self.tool is not None and (self.sketch or self.snapping):
            self.hover_xy = self.snapped(x, y)
            self._draw_sketch()
        val = None
        try:
            val = self.raster.value(int(p.y()), int(p.x()))
        except Exception:  # noqa: BLE001 - a broken tile must not break the cursor
            val = None
        self.moved.emit(x, y, val)

    def scrollContentsBy(self, dx, dy):  # noqa: N802
        super().scrollContentsBy(dx, dy)
        self.debounce.start()

    # -- detail tiles -------------------------------------------------------------
    def _load_detail(self):
        r = self.raster
        if r is None:
            return
        scale = self.transform().m11()  # screen pixels per raster pixel
        if scale * self.preview_step < 1.3:  # the preview is sharp enough
            self.detail.setPixmap(QPixmap())
            return
        vis = self.mapToScene(self.viewport().rect()).boundingRect()
        c0, r0 = max(0, int(vis.left())), max(0, int(vis.top()))
        c1, r1 = min(r.cols, int(math.ceil(vis.right()))), min(r.rows, int(math.ceil(vis.bottom())))
        if c1 <= c0 or r1 <= r0:
            return
        step = max(1, int(1 / scale))
        while (r1 - r0) * (c1 - c0) / step**2 > 8_000_000:
            step += 1
        self._req += 1
        req = self._req
        self._pending = (req, r0, c0, step, self._pool.submit(r.window_rgba, r0, c0, r1 - r0, c1 - c0, step))
        self.poll.start()

    def _check_detail(self):
        if self._pending is None:
            self.poll.stop()
            return
        req, r0, c0, step, fut = self._pending
        if not fut.done():
            return
        self._pending = None
        self.poll.stop()
        if req != self._req:
            return
        try:
            rgba = fut.result()
        except Exception:  # noqa: BLE001
            rgba = None
        if rgba is None:
            return
        self.detail.setPixmap(QPixmap.fromImage(to_qimage(rgba)))
        self.detail.setTransform(self.detail.transform().fromScale(step, step))
        self.detail.setPos(c0, r0)

    def wait_detail(self, timeout: float = 10.0) -> bool:
        """For tests: finish a pending detail read."""
        import time

        end = time.monotonic() + timeout
        if self.debounce.isActive():
            self.debounce.stop()
            self._load_detail()
        while self._pending is not None and time.monotonic() < end:
            self._pending[4].result(timeout)
            self._check_detail()
        return not self.detail.pixmap().isNull()

    # -- scale bar ------------------------------------------------------------------
    def drawForeground(self, painter: QPainter, rect):  # noqa: N802
        if self.raster is None:
            return
        scale = self.transform().m11()
        if scale <= 0:
            return
        m_per_px = self.raster.geo.res / scale
        target = 120 * m_per_px
        nice = 10 ** math.floor(math.log10(target))
        for f in (5, 2, 1):
            if f * nice <= target:
                nice *= f
                break
        w = nice / m_per_px
        painter.save()
        painter.resetTransform()
        h = self.viewport().height()
        x0, y0 = 18, h - 26
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 120))
        painter.drawRoundedRect(QRectF(x0 - 8, y0 - 18, w + 16, 30), 6, 6)
        painter.setPen(QPen(QColor("white"), 2))
        painter.drawLine(QPointF(x0, y0), QPointF(x0 + w, y0))
        painter.drawLine(QPointF(x0, y0 - 4), QPointF(x0, y0 + 4))
        painter.drawLine(QPointF(x0 + w, y0 - 4), QPointF(x0 + w, y0 + 4))
        txt = f"{nice:g} m" if nice >= 1 else f"{nice * 100:g} cm"
        painter.drawText(QRectF(x0, y0 - 18, w, 14), Qt.AlignCenter, txt)
        painter.restore()


class MapPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.layers: list[data.RasterLayer] = []
        self.workdir: Path | None = None
        self.outputs: dict = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.setSpacing(12)
        bar = QHBoxLayout()
        bar.addWidget(label(tr("Map"), "title"))
        bar.addSpacing(16)
        self.layer_pick = QComboBox()
        self.layer_pick.setMinimumWidth(230)
        self.layer_pick.currentIndexChanged.connect(self._layer_changed)
        bar.addWidget(self.layer_pick)
        self.cams = QCheckBox(tr("Cameras"))
        self.cams.setChecked(True)
        self.cams.toggled.connect(lambda on: self.view.show_markers("cameras", on))
        self.gcps = QCheckBox(tr("Ground control"))
        self.gcps.setChecked(True)
        self.gcps.toggled.connect(lambda on: self.view.show_markers("gcps", on))
        bar.addSpacing(10)
        bar.addWidget(self.cams)
        bar.addWidget(self.gcps)
        bar.addStretch(1)
        bar.addWidget(button(tr("Fit"), "flat", "fit", lambda: self.view.fit_all()))
        self.measure_btn = button(tr("Measure"), "flat", "target", tip=tr("Distances, areas, profiles, "
                                                                          "cross-sections and volumes"))
        self.measure_btn.setCheckable(True)
        self.measure_btn.toggled.connect(self._measure_toggled)
        bar.addWidget(self.measure_btn)
        self.digitize_btn = button(tr("Digitize"), "flat", "pen", tip=tr("Draw points, lines and polygons with "
                                                                          "attributes; import and export GIS files"))
        self.digitize_btn.setCheckable(True)
        self.digitize_btn.toggled.connect(self._digitize_toggled)
        bar.addWidget(self.digitize_btn)
        self.seams_btn = button(tr("Seamlines"), "flat", "layers", tip=tr("Which photo each area of the "
                                                                          "orthomosaic comes from; take an area "
                                                                          "from another photo"))
        self.seams_btn.setCheckable(True)
        self.seams_btn.toggled.connect(self._seams_toggled)
        bar.addWidget(self.seams_btn)
        self.open_btn = button(tr("Open file"), "flat", "external", self._open_file)
        bar.addWidget(self.open_btn)
        outer.addLayout(bar)
        self.stack = QStackedLayout()
        self.view = MapView()
        self.view.moved.connect(self._moved)
        from topolux.gui.digitize_panel import DigitizePanel
        from topolux.gui.measure_panel import MeasurePanel
        from topolux.gui.seams_panel import SeamsPanel

        self.panel = MeasurePanel(self.view)
        self.panel.shapes_changed.connect(self._shapes)
        self.panel.setVisible(False)
        self.digitize = DigitizePanel(self.view)
        self.digitize.shapes_changed.connect(self._shapes)
        self.digitize.setVisible(False)
        self.digitize.active = False
        self.seams = SeamsPanel(self.view)
        self.seams.shapes_changed.connect(self._shapes)
        self.seams.setVisible(False)
        frame = QWidget()
        fl = QHBoxLayout(frame)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addWidget(self.view, 1)
        fl.addWidget(self.panel)
        fl.addWidget(self.digitize)
        fl.addWidget(self.seams)
        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addStretch(1)
        self.empty_text = label(tr("Maps show here once the orthomosaic or the surface model is ready."), "muted")
        self.empty_text.setAlignment(Qt.AlignCenter)
        el.addWidget(self.empty_text)
        el.addStretch(1)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(frame)
        outer.addLayout(self.stack, 1)
        foot = QHBoxLayout()
        self.coords = label("", "muted", selectable=True)
        self.coords.setFont(theme.mono_font(9))
        foot.addWidget(self.coords, 1)
        self.legend = label("", "muted")
        foot.addWidget(self.legend)
        outer.addLayout(foot)

    @property
    def preview_pick(self):
        return self.layer_pick

    def set_outputs(self, outputs: dict, workdir: Path | None, project=None):
        self.outputs, self.workdir = outputs, workdir
        self.panel.set_project(project, outputs)
        self.digitize.set_project(project, outputs)
        self.seams.set_project(project, outputs)
        cur = self.layer_pick.currentData()
        self.layers = data.raster_layers(outputs)
        self.layer_pick.blockSignals(True)
        self.layer_pick.clear()
        for ly in self.layers:
            self.layer_pick.addItem(tr(ly.title), ly.key)
        self.layer_pick.blockSignals(False)
        self.stack.setCurrentIndex(1 if self.layers else 0)
        if self.layers:
            i = max(0, self.layer_pick.findData(cur)) if cur else 0
            self.layer_pick.setCurrentIndex(i)
            self._layer_changed(i)
        else:
            self.view.set_layer(None)
            self.coords.clear()
            self.legend.clear()

    def _layer_changed(self, i):
        if not (0 <= i < len(self.layers)):
            return
        ly = self.layers[i]
        self.view.set_layer(ly)
        self.seams.refresh_overlay()
        r = self.view.raster
        if r is None:
            return
        if r.stats:
            self.legend.setText(tr("Height {lo} to {hi} m", lo=f"{r.stats[0]:.1f}", hi=f"{r.stats[1]:.1f}"))
        else:
            self.legend.setText(tr("{w} × {h} px, {res} per pixel", w=number(r.cols), h=number(r.rows),
                                   res=_res_text(r.geo.res)))
        self._markers()

    def _markers(self):
        r = self.view.raster
        if r is None:
            return
        crs = r.geo.crs
        cams = []
        md = data.model_dir(self.outputs)
        if md is not None:
            try:
                names, xyz, mcrs = data.camera_centers(md)
                if mcrs is None or crs is None or mcrs == crs:
                    cams = [(n, p[0], p[1], "cam") for n, p in zip(names, xyz)]
            except Exception:  # noqa: BLE001
                cams = []
        self.view.set_markers("cameras", cams, self.cams.isChecked())
        gcps = []
        if self.workdir is not None:
            for q in data.control_points(self.workdir):
                if q["crs"] is None or crs is None or q["crs"] == crs:
                    gcps.append((q["name"], q["xyz"][0], q["xyz"][1], q["role"]))
        self.view.set_markers("gcps", gcps, self.gcps.isChecked())

    def _moved(self, x, y, val):
        r = self.view.raster
        crs = (r.geo.crs or "") if r else ""
        txt = f"X {x:,.2f}   Y {y:,.2f}".replace(",", " ")
        if val is not None:
            txt += f"   Z {val:.2f} m"
        self.coords.setText(f"{txt}   {crs}")

    def _shapes(self):
        """Measurements and drawn layers together on the map."""
        self.view.set_shapes(self.panel.shapes() + self.digitize.shapes() + self.seams.shapes())

    def _others_off(self, keep):
        for b in (self.measure_btn, self.digitize_btn, self.seams_btn):
            if b is not keep and b.isChecked():
                b.setChecked(False)

    def _seams_toggled(self, on: bool):
        if on:
            self._others_off(self.seams_btn)
            if self.layer_pick.currentData() != "ortho" and self.layer_pick.findData("ortho") >= 0:
                self.layer_pick.setCurrentIndex(self.layer_pick.findData("ortho"))
        self.seams.setVisible(on)
        self.seams.set_active(on)

    def _measure_toggled(self, on: bool):
        if on:
            self._others_off(self.measure_btn)
        self.panel.setVisible(on)
        if not on:
            self.panel.set_tool(None)

    def _digitize_toggled(self, on: bool):
        if on:
            self._others_off(self.digitize_btn)
        self.digitize.setVisible(on)
        self.digitize.active = on
        if not on:
            self.digitize.set_tool(None)

    def _open_file(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        i = self.layer_pick.currentIndex()
        if 0 <= i < len(self.layers):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.layers[i].tif)))


def _res_text(res: float) -> str:
    return f"{res * 100:.1f} cm" if res < 1 else f"{res:.2f} m"
