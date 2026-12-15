"""3D page: point cloud viewer that needs no OpenGL.

Points are projected and drawn with NumPy into an image, nearest point per
pixel, with eye-dome lighting for depth. That runs the same on every
computer, also in remote desktops and virtual machines without a GPU
driver. While you drag, a thinned set keeps the view fluid; the full set is
drawn as soon as you stop.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QSlider, QStackedLayout, QVBoxLayout, QWidget

from topolux.gui import data, theme
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import button, label

_RAMP = np.array([
    [0.00, 48, 18, 140], [0.20, 40, 110, 200], [0.40, 40, 180, 160],
    [0.60, 150, 210, 80], [0.80, 250, 200, 50], [1.00, 240, 80, 40],
], float)


def ramp(t: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t, _RAMP[:, 0], _RAMP[:, c]) for c in (1, 2, 3)], axis=-1).astype(np.uint8)


def render(xyz: np.ndarray, rgb: np.ndarray, cam: np.ndarray, target: np.ndarray, w: int, h: int,
           fov_deg: float = 50.0, point_size: int = 2, edl: float = 1.0, background=(11, 17, 18)):
    """RGB image (h, w, 3) and per-pixel depth of points ``xyz`` (N, 3) seen from ``cam`` toward ``target``."""
    f = target - cam
    f = f / max(np.linalg.norm(f), 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.stack([r, u, f]).astype(np.float32)
    d = (xyz - cam.astype(np.float32)) @ M.T
    z = d[:, 2]
    keep = z > 1e-3
    d, cols = d[keep], rgb[keep]
    z = d[:, 2]
    focal = (h / 2) / math.tan(math.radians(fov_deg) / 2)
    sx = (w / 2 + focal * d[:, 0] / z).astype(np.int32)
    sy = (h / 2 - focal * d[:, 1] / z).astype(np.int32)
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    sx, sy, z, cols = sx[inside], sy[inside], z[inside], cols[inside]
    order = np.argsort(-z, kind="stable")  # far first, so nearer points overwrite
    sx, sy, z, cols = sx[order], sy[order], z[order], cols[order]
    img = np.empty((h, w, 3), np.uint8)
    img[:] = background
    depth = np.full((h, w), np.inf, np.float32)
    s = max(1, int(point_size))
    offs = [(dx, dy) for dy in range(s) for dx in range(s)] if s > 1 else [(0, 0)]
    half = (s - 1) // 2
    for dx, dy in offs:
        x = np.clip(sx + dx - half, 0, w - 1)
        y = np.clip(sy + dy - half, 0, h - 1)
        flat = y * w + x
        img.reshape(-1, 3)[flat] = cols
        depth.reshape(-1)[flat] = z
    if edl > 0:
        valid = np.isfinite(depth)
        if valid.any():
            L = np.where(valid, np.log2(np.where(valid, depth, 1.0)), 0.0).astype(np.float32)
            acc = np.zeros_like(L)
            for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                Ln = np.roll(np.roll(L, dy, 0), dx, 1)
                vn = np.roll(np.roll(valid, dy, 0), dx, 1)
                acc += np.where(vn, np.maximum(0.0, L - Ln), 0.0)
            shade = np.exp(-edl * 60.0 * acc / 8.0)
            img = np.where(valid[..., None], (img * shade[..., None]).astype(np.uint8), img)
    return img, depth


class PointView(QWidget):
    """Orbit (left drag), pan (right or middle drag), zoom (wheel), reset (double click).

    With ``measuring`` on, a click without dragging picks the point under the
    cursor (``picked``); the picks are joined by a line.
    """

    picked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.measuring = False
        self.picks: list[np.ndarray] = []
        self._depth = None
        self._press = None
        self.setMouseTracking(False)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.xyz = np.zeros((0, 3), np.float32)
        self.colors = np.zeros((0, 3), np.uint8)
        self.cams = np.zeros((0, 3), np.float32)
        self.show_cams = True
        self.point_size = 2
        self.edl = 1.0
        self.yaw, self.pitch, self.dist = 0.6, 0.75, 100.0
        self.target = np.zeros(3)
        self.radius = 50.0
        self.image: QImage | None = None
        self.interactive_points = 250_000
        self._drag = None
        self._moving = False
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.setInterval(180)
        self.idle.timeout.connect(self._settle)
        self._dirty = QTimer(self)
        self._dirty.setSingleShot(True)
        self._dirty.setInterval(0)
        self._dirty.timeout.connect(self._render)

    def set_cloud(self, xyz: np.ndarray, colors: np.ndarray, cams: np.ndarray | None = None):
        n = len(xyz)
        perm = np.random.default_rng(0).permutation(n)  # a prefix is an even thinning
        self.xyz = np.ascontiguousarray(xyz[perm], np.float32)
        self.colors = np.ascontiguousarray(colors[perm], np.uint8)
        self.cams = np.zeros((0, 3), np.float32) if cams is None else np.asarray(cams, np.float32)
        self.reset_view()

    def set_colors(self, colors: np.ndarray, perm_applied: bool = True):
        self.colors = np.ascontiguousarray(colors, np.uint8)
        self.update_view()

    def reset_view(self):
        if len(self.xyz):
            lo, hi = np.percentile(self.xyz, [1, 99], axis=0)
            self.target = ((lo + hi) / 2).astype(float)
            self.radius = float(max(np.linalg.norm(hi - lo) / 2, 1e-3))
        self.yaw, self.pitch = 0.6, 0.75
        self.dist = self.radius * 2.4
        self.update_view()

    def camera(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        return self.target + self.dist * np.array([cp * math.sin(self.yaw), -cp * math.cos(self.yaw),
                                                    math.sin(self.pitch)])

    def update_view(self):
        self._dirty.start()

    def _render(self):
        w, h = max(self.width(), 2), max(self.height(), 2)
        n = len(self.xyz)
        bg = QColor(theme.colors().viewer_bg)
        if n == 0:
            self.image = None
            self.update()
            return
        m = min(n, self.interactive_points) if self._moving else n
        img, self._depth = render(self.xyz[:m], self.colors[:m], self.camera(), self.target, w, h,
                                  point_size=self.point_size, edl=self.edl,
                                  background=(bg.red(), bg.green(), bg.blue()))
        self.image = QImage(img.data, w, h, img.strides[0], QImage.Format_RGB888).copy()
        self.update()

    def _settle(self):
        self._moving = False
        self.update_view()

    def _basis(self):
        cam = self.camera()
        f = self.target - cam
        f = f / np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        if np.linalg.norm(r) < 1e-6:
            r = np.array([1.0, 0.0, 0.0])
        r /= np.linalg.norm(r)
        return cam, r, np.cross(r, f), f

    def pick(self, px: float, py: float, radius: int = 5) -> np.ndarray | None:
        """The point drawn nearest to the pixel (px, py), within ``radius`` pixels; None over the background."""
        d = self._depth
        if d is None or d.shape != (max(self.height(), 2), max(self.width(), 2)):
            return None
        h, w = d.shape
        x, y = int(round(px)), int(round(py))
        if not (0 <= x < w and 0 <= y < h):
            return None
        y0, y1, x0, x1 = max(0, y - radius), min(h, y + radius + 1), max(0, x - radius), min(w, x + radius + 1)
        win = d[y0:y1, x0:x1]
        if not np.isfinite(win).any():
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist = np.where(np.isfinite(win), (yy - y) ** 2 + (xx - x) ** 2, np.inf)
        k = np.unravel_index(np.argmin(dist), dist.shape)
        z = float(win[k])
        sx, sy = xx[k], yy[k]
        focal = (h / 2) / math.tan(math.radians(50.0) / 2)
        cam, r, u, f = self._basis()
        return cam + r * ((sx - w / 2) * z / focal) + u * ((h / 2 - sy) * z / focal) + f * z

    def clear_picks(self):
        self.picks = []
        self.picked.emit()
        self.update()

    def _project(self, pts: np.ndarray):
        cam = self.camera()
        f = self.target - cam
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        r /= max(np.linalg.norm(r), 1e-9)
        u = np.cross(r, f)
        d = (pts - cam) @ np.stack([r, u, f]).T
        h = self.height()
        focal = (h / 2) / math.tan(math.radians(50) / 2)
        ok = d[:, 2] > 1e-3
        x = self.width() / 2 + focal * d[:, 0] / np.where(ok, d[:, 2], 1)
        y = h / 2 - focal * d[:, 1] / np.where(ok, d[:, 2], 1)
        return x, y, ok

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.colors().viewer_bg))
        if self.image is not None:
            if self.image.width() != self.width() or self.image.height() != self.height():
                p.drawImage(self.rect(), self.image)
                self.update_view()
            else:
                p.drawImage(0, 0, self.image)
        if self.show_cams and len(self.cams):
            x, y, ok = self._project(self.cams.astype(float))
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(20, 20, 20), 1))
            p.setBrush(QColor(theme.colors().warn))
            for xi, yi, o in zip(x, y, ok):
                if o:
                    p.drawEllipse(QPointF(xi, yi), 3.2, 3.2)
        if self.picks:
            x, y, ok = self._project(np.asarray(self.picks, float))
            p.setRenderHint(QPainter.Antialiasing)
            pen = QPen(QColor(theme.colors().warn), 2)
            p.setPen(pen)
            for i in range(1, len(self.picks)):
                if ok[i - 1] and ok[i]:
                    p.drawLine(QPointF(x[i - 1], y[i - 1]), QPointF(x[i], y[i]))
                    d = float(np.linalg.norm(self.picks[i] - self.picks[i - 1]))
                    p.setPen(QColor("white"))
                    p.drawText(QPointF((x[i - 1] + x[i]) / 2 + 6, (y[i - 1] + y[i]) / 2 - 6), f"{d:.3f} m")
                    p.setPen(pen)
            p.setBrush(QColor(theme.colors().warn))
            p.setPen(QPen(QColor(20, 20, 20), 1))
            for xi, yi, o in zip(x, y, ok):
                if o:
                    p.drawEllipse(QPointF(xi, yi), 4.5, 4.5)
        p.setPen(QColor(255, 255, 255, 140))
        hint = (tr("Click points on the cloud to measure · drag to orbit · wheel to zoom") if self.measuring else
                tr("Drag to orbit · right-drag to pan · wheel to zoom · double-click to reset"))
        p.drawText(QRectF(12, self.height() - 26, self.width() - 24, 20), Qt.AlignLeft | Qt.AlignVCenter, hint)
        p.end()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self.update_view()

    def mousePressEvent(self, ev):  # noqa: N802
        self._drag = (ev.button(), ev.position(), self.yaw, self.pitch, self.target.copy())
        self._press = ev.position()

    def mouseMoveEvent(self, ev):  # noqa: N802
        if self._drag is None:
            return
        btn, start, yaw, pitch, target = self._drag
        d = ev.position() - start
        self._moving = True
        if btn == Qt.LeftButton:
            self.yaw = yaw - d.x() * 0.008
            self.pitch = max(-1.5, min(1.55, pitch + d.y() * 0.008))
        else:
            cam = self.camera()
            f = self.target - cam
            f /= np.linalg.norm(f)
            r = np.cross(f, [0, 0, 1.0])
            r /= max(np.linalg.norm(r), 1e-9)
            u = np.cross(r, f)
            k = self.dist * 2 * math.tan(math.radians(25)) / max(self.height(), 1)
            self.target = target - r * d.x() * k + u * d.y() * k
        self.idle.start()
        self.update_view()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        press, self._press = self._press, None
        self._drag = None
        self.idle.start()
        if (self.measuring and ev.button() == Qt.LeftButton and press is not None
                and (ev.position() - press).manhattanLength() < 4):
            self._moving = False
            pt = self.pick(ev.position().x(), ev.position().y())
            if pt is not None:
                self.picks.append(pt)
                self.picked.emit()
                self.update()

    def mouseDoubleClickEvent(self, ev):  # noqa: N802
        if self.measuring:
            return
        self.reset_view()

    def wheelEvent(self, ev):  # noqa: N802
        f = 0.85 if ev.angleDelta().y() > 0 else 1 / 0.85
        self.dist = max(self.radius * 0.02, min(self.radius * 20, self.dist * f))
        self._moving = True
        self.idle.start()
        self.update_view()


class ViewerPage(QWidget):
    measurement_saved = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.project = None
        self.sources: list[tuple[str, str, Path]] = []
        self.outputs: dict = {}
        self.cloud: data.Cloud | None = None
        self._center = np.zeros(3)
        self._perm_inv = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.setSpacing(12)
        bar = QHBoxLayout()
        bar.addWidget(label(tr("3D view"), "title"))
        bar.addSpacing(16)
        self.source = QComboBox()
        self.source.setMinimumWidth(220)
        self.source.currentIndexChanged.connect(self._load)
        bar.addWidget(self.source)
        self.mode = QComboBox()
        self.mode.addItem(tr("Photo colours"), "rgb")
        self.mode.addItem(tr("Height"), "height")
        self.mode.addItem(tr("Point classes"), "class")
        self.mode.currentIndexChanged.connect(self._recolor)
        bar.addWidget(self.mode)
        bar.addSpacing(8)
        bar.addWidget(label(tr("Point size"), "muted"))
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(1, 5)
        self.size.setValue(2)
        self.size.setFixedWidth(90)
        self.size.valueChanged.connect(self._style)
        bar.addWidget(self.size)
        self.edl = QCheckBox(tr("Depth shading"))
        self.edl.setChecked(True)
        self.edl.toggled.connect(self._style)
        bar.addWidget(self.edl)
        self.cams = QCheckBox(tr("Cameras"))
        self.cams.setChecked(True)
        self.cams.toggled.connect(self._style)
        bar.addWidget(self.cams)
        bar.addStretch(1)
        self.measure_btn = button(tr("Measure distance"), "flat", "target",
                                  tip=tr("Pick points on the cloud; the distance between them is shown"))
        self.measure_btn.setCheckable(True)
        self.measure_btn.toggled.connect(self._measure_toggled)
        bar.addWidget(self.measure_btn)
        bar.addWidget(button(tr("Reset view"), "flat", "fit", lambda: self.view.reset_view()))
        outer.addLayout(bar)
        self.stack = QStackedLayout()
        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.addStretch(1)
        t = label(tr("The 3D view opens once a point cloud is ready."), "muted")
        t.setAlignment(Qt.AlignCenter)
        el.addWidget(t)
        el.addStretch(1)
        self.view = PointView()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.view)
        outer.addLayout(self.stack, 1)
        self.info = label("", "muted")
        mrow = QHBoxLayout()
        self.mtext = label("", None, selectable=True)
        mrow.addWidget(self.mtext, 1)
        self.undo_btn = button(tr("Undo point"), "flat", "back", self._undo_pick)
        self.clear_btn = button(tr("Clear"), "flat", "x", lambda: self.view.clear_picks())
        self.save_btn = button(tr("Save measurement"), "flat", "check", self.save_measurement)
        for b in (self.undo_btn, self.clear_btn, self.save_btn):
            mrow.addWidget(b)
        self.mbar = QWidget()
        self.mbar.setLayout(mrow)
        mrow.setContentsMargins(0, 0, 0, 0)
        self.mbar.setVisible(False)
        outer.addWidget(self.mbar)
        outer.addWidget(self.info)
        self.view.picked.connect(self._picks_changed)
        self._loaded_key = None

    def set_outputs(self, outputs: dict, active: bool = False, project=None):
        self.project = project
        self.save_btn.setEnabled(project is not None)
        self.outputs = outputs
        new = data.cloud_sources(outputs)
        if [s[2] for s in new] == [s[2] for s in self.sources] and self.cloud is not None:
            return
        self.sources = new
        self.cloud = None
        self._loaded_key = None
        self.source.blockSignals(True)
        self.source.clear()
        for key, title, _ in self.sources:
            self.source.addItem(tr(title), key)
        self.source.blockSignals(False)
        self.stack.setCurrentIndex(1 if self.sources else 0)
        if not self.sources:
            self.view.set_cloud(np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
            self.info.clear()
        elif active:
            self._load(0)

    def ensure_loaded(self):
        if self.sources and self.cloud is None:
            self._load(max(0, self.source.currentIndex()))

    def _load(self, i):
        if not (0 <= i < len(self.sources)):
            return
        key, title, path = self.sources[i]
        if self._loaded_key == (key, str(path)):
            return
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.cloud = data.load_cloud(path)
        except Exception as exc:  # noqa: BLE001
            self.cloud = None
            self.info.setText(tr("Could not read {f}: {e}", f=path.name, e=exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._loaded_key = (key, str(path))
        c = self.cloud
        self._center = np.median(c.xyz, axis=0) if len(c.xyz) else np.zeros(3)
        cams = None
        md = data.model_dir(self.outputs)
        if md is not None:
            try:
                cams = data.camera_centers(md)[1] - self._center
            except Exception:  # noqa: BLE001
                cams = None
        idx = self.mode.findData("class")
        self.mode.model().item(idx).setEnabled(c.classes is not None)
        if self.mode.currentData() == "class" and c.classes is None:
            self.mode.setCurrentIndex(0)
        self.view.set_cloud(c.xyz - self._center, self._colors(), cams)
        self.view.clear_picks()
        shown = len(c.xyz)
        self.info.setText(tr("{n} points", n=number(c.total)) +
                          ("" if shown == c.total else "  ·  " + tr("{m} shown", m=number(shown))))
        self._style()

    def _colors(self) -> np.ndarray:
        c = self.cloud
        mode = self.mode.currentData()
        if mode == "class" and c.classes is not None:
            lut = np.full((256, 3), 160, np.uint8)
            for k, v in data.CLASS_COLORS.items():
                lut[k] = v
            return lut[c.classes]
        if mode == "height" or c.rgb is None:
            z = c.xyz[:, 2]
            lo, hi = np.percentile(z, [2, 98])
            return ramp(np.clip((z - lo) / max(hi - lo, 1e-9), 0, 1))
        return c.rgb

    def _recolor(self, *_):
        if self.cloud is None:
            return
        cols = self._colors()
        perm = np.random.default_rng(0).permutation(len(cols))
        self.view.set_colors(cols[perm])

    def _style(self, *_):
        self.view.point_size = self.size.value()
        self.view.edl = 1.0 if self.edl.isChecked() else 0.0
        self.view.show_cams = self.cams.isChecked()
        self.view.update_view()

    # -- measuring --------------------------------------------------------------------
    def _measure_toggled(self, on: bool):
        self.view.measuring = on
        self.mbar.setVisible(on)
        if not on:
            self.view.clear_picks()
        self._picks_changed()
        self.view.update()

    def _undo_pick(self):
        if self.view.picks:
            self.view.picks.pop()
            self.view.picked.emit()
            self.view.update()

    def picked_points(self) -> np.ndarray:
        """The picked points in the cloud's own (absolute) coordinates."""
        return np.asarray(self.view.picks, float).reshape(-1, 3) + self._center

    def _picks_changed(self):
        from topolux.measure import distance

        pts = self.picked_points()
        self.undo_btn.setEnabled(len(pts) > 0)
        self.clear_btn.setEnabled(len(pts) > 0)
        self.save_btn.setEnabled(self.project is not None and len(pts) >= 2)
        if len(pts) == 0:
            self.mtext.setText(tr("Click a point on the cloud."))
        elif len(pts) == 1:
            p = pts[0]
            self.mtext.setText(f"X {number(p[0], 3)}   Y {number(p[1], 3)}   Z {number(p[2], 3)}")
        else:
            r = distance(pts)
            self.mtext.setText(tr("3D length {d} m · horizontal {h} m · height difference {z} m",
                                  d=number(r["length_3d_m"], 3), h=number(r["length_2d_m"], 3),
                                  z=number(r["dz_m"], 3)))

    def save_measurement(self):
        from topolux.measure import Measurement, distance, summary

        pts = self.picked_points()
        if self.project is None or len(pts) < 2:
            return None
        m = Measurement("distance", pts, result=summary(distance(pts)), source="3d")
        self.project.measurements().add(m)
        self.mtext.setText(tr("Saved as {name}", name=m.name))
        self.measurement_saved.emit()
        return m
