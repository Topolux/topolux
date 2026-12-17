"""Control points page: mark ground control and check points in the photos.

The points table holds every point with its role (control, check or manual
tie point: a spot marked in the photos without coordinates, which ties photos
that the matching left loose), its coordinates, the number of photos it is
marked in and its error after the last run. Names and coordinates are edited
in the table; "New control point" types in a surveyed point by hand. For the
selected point the photo list shows the photos it is marked in, then the
photos that should show it, best first, with the predicted position. A click
in the photo places the mark; the next photo opens by itself.

Before any processing the predictions come from the GPS position, height and
gimbal angles of each photo; after "Find the points in the photos" (the
pipeline up to georeferencing) they come from the aligned model. After the
first mark of a point they come from where its line of sight meets the
aligned model, and once it is marked in two photos from the triangulated
point itself.

Every change is written to the project's control files at once.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import icons, theme
from topolux.gui.i18n import tr
from topolux.gui.imageview import ImageView
from topolux.gui.widgets import Card, Switch, button, label

log = logging.getLogger(__name__)
ROLE_ORDER = {"gcp": 0, "cp": 1, "mtp": 2}
# columns of the points table
C_NAME, C_ROLE, C_X, C_Y, C_Z, C_PHOTOS, C_EXY, C_EZ = range(8)
DEFAULT_SIGMA = (0.02, 0.02, 0.03)

POINTS_FILE = "control_points.csv"  # written beside topolux.toml
MARKS_FILE = "control_marks.csv"
ZOOM_SPAN = 360  # image pixels across the view when zoomed to a point
OVERVIEW_SIZE = 168  # longest side of the overview in the corner of the photo, screen pixels

_pool = ThreadPoolExecutor(1, thread_name_prefix="topolux-marking")


def load_image(path) -> QImage:
    """The photo as stored, without the EXIF rotation (marks are in stored pixel coordinates)."""
    r = QImageReader(str(path))
    r.setAutoTransform(False)
    img = r.read()
    if not img.isNull():
        return img
    try:  # HEIC/HEIF and RAW through Pillow
        from PIL import Image

        from topolux.io import formats

        formats.register()
        with Image.open(path) as im:
            im = im.convert("RGB")
            data = im.tobytes()
            q = QImage(data, im.width, im.height, 3 * im.width, QImage.Format_RGB888)
            return q.copy()
    except Exception:  # noqa: BLE001 - an unreadable file shows as empty
        return QImage()


def _m(v) -> str:
    if v is None:
        return "–"
    v = abs(float(v))
    return f"{v * 100:.1f} cm" if v < 1 else f"{v:.2f} m"


def _marker(kind: str) -> QGraphicsPathItem:
    """A cross in a circle that keeps its size on screen; ``mark`` is solid, ``guess`` dashed."""
    c = theme.colors()
    path = QPainterPath()
    r = 11.0 if kind == "mark" else 16.0
    path.addEllipse(QPointF(0, 0), r, r)
    for a, b in (((-r - 6, 0), (-4, 0)), ((4, 0), (r + 6, 0)), ((0, -r - 6), (0, -4)), ((0, 4), (0, r + 6))):
        path.moveTo(*a)
        path.lineTo(*b)
    item = QGraphicsPathItem(path)
    pen = QPen(QColor(c.ok if kind == "mark" else c.warn))
    pen.setWidthF(2.0)
    pen.setCosmetic(True)
    if kind != "mark":
        pen.setStyle(Qt.DashLine)
    item.setPen(pen)
    item.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
    item.setZValue(10 if kind == "mark" else 5)
    item.hide()
    return item


class Overview(QWidget):
    """The whole photo, small, in a corner of the photo view, with the part in view as a frame.

    A click or a drag in it moves the view there. It hides while the whole photo
    is in view.
    """

    def __init__(self, view: "MarkView"):
        super().__init__(view)
        self.view = view
        self.thumb = QPixmap()
        self.enabled = True
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tr("Part of the photo in view; click to move there"))
        self.hide()

    def set_image(self, img: QImage):
        if img.isNull():
            self.thumb = QPixmap()
        else:
            self.thumb = QPixmap.fromImage(img.scaled(QSize(OVERVIEW_SIZE, OVERVIEW_SIZE), Qt.KeepAspectRatio,
                                                      Qt.SmoothTransformation))
        self.setFixedSize(self.thumb.size() + QSize(4, 4) if not self.thumb.isNull() else QSize(0, 0))
        self.refresh()

    def _scale(self) -> float:
        w = self.view.item.pixmap().width()
        return self.thumb.width() / w if w else 0.0

    def visible_rect(self) -> QRectF:
        """The part of the photo in view, in image pixels."""
        r = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        return r.intersected(self.view.item.boundingRect())

    def refresh(self):
        pm = self.view.item.pixmap()
        show = self.enabled and not self.thumb.isNull() and not pm.isNull()
        if show:
            r = self.visible_rect()
            show = r.width() < pm.width() * 0.98 or r.height() < pm.height() * 0.98
        if show:
            vp = self.view.viewport().geometry()
            self.move(vp.right() - self.width() - 8, vp.bottom() - self.height() - 8)
            self.raise_()
        self.setVisible(show)
        if show:
            self.update()

    def paintEvent(self, _ev):  # noqa: N802 - Qt naming
        if self.thumb.isNull():
            return
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(c.viewer_bg))
        p.drawPixmap(2, 2, self.thumb)
        k = self._scale()
        r = self.visible_rect()
        frame = QRectF(2 + r.x() * k, 2 + r.y() * k, max(r.width() * k, 3), max(r.height() * k, 3))
        pen = QPen(QColor(c.accent))
        pen.setWidthF(2.0)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(frame)
        for item, col in ((self.view.guess, c.warn), (self.view.mark, c.ok)):
            if item.isVisible():
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(col))
                p.drawEllipse(QPointF(2 + item.pos().x() * k, 2 + item.pos().y() * k), 3.0, 3.0)
        p.setPen(QPen(QColor(c.border)))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRect(0, 0, self.width() - 1, self.height() - 1))
        p.end()

    def _go(self, pos):
        k = self._scale()
        if k > 0:
            self.view.centerOn(QPointF((pos.x() - 2) / k, (pos.y() - 2) / k))
            self.refresh()

    def mousePressEvent(self, ev):  # noqa: N802
        if ev.button() == Qt.LeftButton:
            self._go(ev.position())
        ev.accept()

    def mouseMoveEvent(self, ev):  # noqa: N802
        if ev.buttons() & Qt.LeftButton:
            self._go(ev.position())
        ev.accept()

    def mouseReleaseEvent(self, ev):  # noqa: N802
        ev.accept()


class MarkView(ImageView):
    """Photo view: a click places the mark, a drag moves the view, a right click removes the mark.

    Besides the mark it draws the prediction (a dashed cross), the area where
    the point should be (a shaded circle in image pixels) and the line of sight
    through a first mark in another photo (a dashed line).
    """

    placed = Signal(float, float)
    removed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        c = theme.colors()
        self.mark = _marker("mark")
        self.guess = _marker("guess")
        self.area = QGraphicsEllipseItem()
        pen = QPen(QColor(c.warn))
        pen.setCosmetic(True)
        pen.setWidthF(1.5)
        pen.setStyle(Qt.DashLine)
        self.area.setPen(pen)
        fill = QColor(c.warn)
        fill.setAlpha(38)
        self.area.setBrush(QBrush(fill))
        self.area.setZValue(4)
        self.area.hide()
        self.line = QGraphicsPathItem()
        lp = QPen(QColor(c.accent))
        lp.setCosmetic(True)
        lp.setWidthF(2.0)
        lp.setStyle(Qt.DashLine)
        self.line.setPen(lp)
        self.line.setZValue(3)
        self.line.hide()
        for item in (self.line, self.area, self.mark, self.guess):
            self.scene().addItem(item)
        self.overview = Overview(self)
        self._press = None
        self.setCursor(Qt.CrossCursor)
        self.viewport().setCursor(Qt.CrossCursor)

    def show_image(self, img: QImage) -> bool:
        if img.isNull():
            self.clear()
            self.overview.set_image(QImage())
            return False
        self.item.setPixmap(QPixmap.fromImage(img))
        self.scene().setSceneRect(self.item.boundingRect())
        self.overview.set_image(img)
        return True

    def set_marks(self, mark, guess, radius: float | None = None, line=None):
        for item, uv in ((self.mark, mark), (self.guess, guess)):
            if uv is None:
                item.hide()
            else:
                item.setPos(float(uv[0]), float(uv[1]))
                item.show()
        if guess is not None and radius:
            r = float(radius)
            self.area.setRect(QRectF(float(guess[0]) - r, float(guess[1]) - r, 2 * r, 2 * r))
            self.area.show()
        else:
            self.area.hide()
        if line is not None and len(line) >= 2:
            path = QPainterPath(QPointF(float(line[0][0]), float(line[0][1])))
            for u, v in line[1:]:
                path.lineTo(float(u), float(v))
            self.line.setPath(path)
            self.line.show()
        else:
            self.line.hide()
        self.overview.refresh()

    def zoom_to(self, uv, span: float = ZOOM_SPAN):
        """Centre ``uv`` with about ``span`` image pixels across the view."""
        self._fit = False
        self.resetTransform()
        vp = self.viewport().size()
        s = max(min(vp.width(), vp.height()) / span, 0.05)
        self.scale(s, s)
        self.centerOn(QPointF(float(uv[0]), float(uv[1])))
        self.overview.refresh()

    def zoom_to_rect(self, rect: QRectF, margin: float = 1.15):
        """Fit ``rect`` (image pixels) in the view, with a margin."""
        c = rect.center()
        span = max(rect.width(), rect.height(), ZOOM_SPAN / 2) * margin
        self.zoom_to((c.x(), c.y()), span)

    def fit(self):
        super().fit()
        self.overview.refresh()

    def resizeEvent(self, ev):  # noqa: N802 - Qt naming
        super().resizeEvent(ev)
        self.overview.refresh()

    def wheelEvent(self, ev):  # noqa: N802
        super().wheelEvent(ev)
        self.overview.refresh()

    def scrollContentsBy(self, dx, dy):  # noqa: N802
        super().scrollContentsBy(dx, dy)
        self.overview.refresh()

    def mousePressEvent(self, ev):  # noqa: N802 - Qt naming
        self._press = ev.position() if ev.button() == Qt.LeftButton else None
        if ev.button() == Qt.RightButton:
            self.removed.emit()
            return
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):  # noqa: N802
        super().mouseReleaseEvent(ev)
        self.viewport().setCursor(Qt.CrossCursor)
        if ev.button() != Qt.LeftButton or self._press is None or self.item.pixmap().isNull():
            return
        if (ev.position() - self._press).manhattanLength() > 4:
            return  # a drag
        p = self.mapToScene(ev.position().toPoint())
        if QRectF(self.item.boundingRect()).contains(p):
            self.placed.emit(float(p.x()), float(p.y()))

    def mouseDoubleClickEvent(self, ev):  # noqa: N802 - a double click places the mark, it does not fit
        ev.accept()


def parse_number(text: str) -> float | None:
    """A typed number; a comma works as the decimal mark, an empty cell is None."""
    t = text.strip().replace(" ", "").replace("\u00a0", "")
    if not t:
        return None
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    v = float(t)
    if not math.isfinite(v):
        raise ValueError(t)
    return v


class PointDialog(QDialog):
    """Name, role, coordinates and accuracy of one point, typed by hand."""

    def __init__(self, parent=None, point=None, crs: str | None = None, taken=()):
        super().__init__(parent)
        self.taken = set(taken) - ({point.name} if point is not None else set())
        self.values: dict | None = None
        title = tr("Edit point") if point is not None else tr("New control point")
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        lay.addWidget(label(title, "title"))
        lay.addWidget(label(tr("Coordinates in {crs}, accuracies in metres.", crs=crs) if crs else
                            tr("Coordinates in the system of the control points, accuracies in metres."),
                            "muted", wrap=True))
        form = QFormLayout()
        form.setSpacing(8)
        self.name = QLineEdit(point.name if point is not None else "")
        self.name.setPlaceholderText(tr("e.g. GCP7"))
        form.addRow(tr("Name"), self.name)
        self.role = QComboBox()
        self.role.addItem(tr("Control point (used in the adjustment)"), "gcp")
        self.role.addItem(tr("Check point (only measures the error)"), "cp")
        if point is not None and point.role == "mtp":
            self.role.addItem(tr("Tie point (no coordinates)"), "mtp")
        form.addRow(tr("Role"), self.role)
        xyz = point.xyz if point is not None else (math.nan,) * 3
        self.xyz = []
        for axis, v in zip((tr("X (easting)"), tr("Y (northing)"), tr("Z (height)")), xyz):
            e = QLineEdit(f"{v:.4f}" if math.isfinite(v) else "")
            self.xyz.append(e)
            form.addRow(axis, e)
        sig = point.sigma if point is not None and point.role != "mtp" else DEFAULT_SIGMA
        row = QHBoxLayout()
        self.sigma = []
        for v in sig:
            e = QLineEdit(f"{v:g}")
            e.setMaximumWidth(90)
            self.sigma.append(e)
            row.addWidget(e)
        row.addStretch(1)
        form.addRow(tr("Accuracy X, Y, Z"), row)
        lay.addLayout(form)
        self.msg = label("", "error", wrap=True)
        self.msg.hide()
        lay.addWidget(self.msg)
        bb = QDialogButtonBox()
        bb.addButton(tr("Save"), QDialogButtonBox.AcceptRole).setProperty("kind", "primary")
        bb.addButton(tr("Cancel"), QDialogButtonBox.RejectRole)
        bb.accepted.connect(self.submit)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.role.currentIndexChanged.connect(self._role_changed)
        if point is not None:
            self.role.setCurrentIndex(max(0, self.role.findData(point.role)))
        self._role_changed()

    def _role_changed(self, *_):
        surveyed = self.role.currentData() != "mtp"
        for e in self.xyz + self.sigma:
            e.setEnabled(surveyed)

    def read(self) -> dict:
        """The typed values; raises ValueError with a message for the user."""
        name = self.name.text().strip()
        if not name:
            raise ValueError(tr("Give the point a name."))
        if name in self.taken:
            raise ValueError(tr("A point named {p} exists.", p=name))
        role = self.role.currentData()
        if role == "mtp":
            return {"name": name, "role": role, "xyz": None, "sigma": None}
        xyz = []
        for e, axis in zip(self.xyz, "XYZ"):
            try:
                v = parse_number(e.text())
            except ValueError:
                v = None
            if v is None:
                raise ValueError(tr("Type a number for {a}.", a=axis))
            xyz.append(v)
        sigma = []
        for e in self.sigma:
            try:
                v = parse_number(e.text())
            except ValueError:
                v = None
            if v is None or v <= 0:
                raise ValueError(tr("Accuracies are positive numbers in metres."))
            sigma.append(v)
        return {"name": name, "role": role, "xyz": tuple(xyz), "sigma": tuple(sigma)}

    def submit(self):
        try:
            self.values = self.read()
        except ValueError as exc:
            self.msg.setText(str(exc))
            self.msg.show()
            return
        self.accept()


class ControlPage(QWidget):
    """``files_changed(points, marks, crs)`` asks the window to point the project at the saved files;
    ``align_requested`` asks it to run the steps up to georeferencing."""

    files_changed = Signal(object, object, object)
    align_requested = Signal()
    continue_requested = Signal()  # go on after a run stopped here for the marks

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.session = None
        self.cfg = None
        self.outputs: dict = {}
        self.accuracy: dict = {}
        self.point: str | None = None
        self.image: str | None = None
        self.running = False
        self.paused = False  # a run stopped after the alignment so the points can be marked
        self._meta: Future | None = None
        self._filling = False
        self._image_cache: tuple[str, QImage] | None = None
        self._checks = None
        self._check: dict = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 18)
        lay.setSpacing(12)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(tr("Control points"), "title"))
        self.sub = label("", "muted", wrap=True)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.import_btn = button(tr("Import points…"), "flat", "file", self.import_points,
                                 tr("Read surveyed points from a CSV or TXT file"))
        self.align_btn = button(tr("Find the points in the photos"), "primary", "target",
                                lambda: self.align_requested.emit(),
                                tr("Align the photos (the steps up to georeferencing) so the points can be shown "
                                   "in every photo"))
        self.realign_btn = button(tr("Find the points again"), "flat", "refresh", lambda: self.align_requested.emit(),
                                  tr("Align again with the marks made since, for closer expected positions"))
        self.new_btn = button(tr("New control point…"), "flat", "plus", self.new_point,
                              tr("Type in a surveyed point (control or check point) with its coordinates"))
        self.tie_btn = button(tr("New tie point"), "flat", "target", self.add_tie_point,
                              tr("A point without coordinates that you mark in several photos to tie them "
                                 "together (MTP), for photos the matching left loose"))
        self.columns_btn = button(tr("Choose columns…"), "primary", "sliders", self.pick_columns,
                                  tr("Say which column of the points file holds the name and each coordinate"))
        self.columns_btn.hide()
        self._columns_file: Path | None = None
        head.addWidget(self.columns_btn)
        head.addWidget(self.import_btn)
        head.addWidget(self.new_btn)
        head.addWidget(self.tie_btn)
        head.addWidget(self.realign_btn)
        head.addWidget(self.align_btn)
        lay.addLayout(head)
        self.pause_bar = QWidget()
        pb = QHBoxLayout(self.pause_bar)
        pb.setContentsMargins(0, 0, 0, 0)
        pb.addWidget(label(tr("The photos are aligned and processing has stopped here. Mark the control and check "
                              "points in the photos, then continue: the model is adjusted on the points and the "
                              "remaining steps follow, without aligning again."), "warn", wrap=True), 1)
        self.continue_btn = button(tr("Continue processing"), "primary", "play",
                                   lambda: self.continue_requested.emit(),
                                   tr("Adjust the model on the marked points and run the remaining steps"))
        pb.addWidget(self.continue_btn)
        self.pause_bar.hide()
        lay.addWidget(self.pause_bar)
        self.empty = label(tr("Import the surveyed points to start, or choose a points file on the Project page."),
                           "muted", wrap=True)
        lay.addWidget(self.empty)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(10)
        pc = Card(tr("Points"), margins=12)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([tr("Point"), tr("Role"), "X", "Y", "Z", tr("Photos"), tr("Error XY"),
                                              tr("Error Z")])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.table.itemChanged.connect(self._cell_edited)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._point_menu)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._point_selected)
        pc.add(self.table, 1)
        self.table_msg = label("", "error", wrap=True)
        self.table_msg.hide()
        pc.add(self.table_msg)
        pc.add(label(tr("Double-click a name or a coordinate to change it; right click a point for more."),
                     "muted", wrap=True))
        self.rmse = label("", "muted", wrap=True)
        pc.add(self.rmse)
        acc_row = QHBoxLayout()
        acc_row.addStretch(1)
        self.export_btn = button(tr("Save accuracy table…"), "flat", "report", self.export_accuracy,
                                 tr("Residuals of every point and the RMSE, as CSV"))
        acc_row.addWidget(self.export_btn)
        pc.add(acc_row)
        ll.addWidget(pc, 3)
        ic = Card(tr("Photos of the point"), margins=12)
        self.all_photos = Switch(tr("All photos"))
        self.all_photos.toggled.connect(lambda _: self._fill_photos())
        ic.header.addWidget(self.all_photos)
        self.photo_note = label("", "muted", wrap=True)
        self.photo_note.hide()
        ic.add(self.photo_note)
        self.photos = QListWidget()
        self.photos.currentItemChanged.connect(self._photo_selected)
        ic.add(self.photos, 1)
        ll.addWidget(ic, 2)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        bar = QHBoxLayout()
        self.photo_title = label("", "h2")
        bar.addWidget(self.photo_title, 1)
        self.remove_btn = button(tr("Remove mark"), "flat", "x", self.remove_mark, tr("Right click or Delete"))
        self.prev_btn = button("", "flat", "back", lambda: self._step(-1), tr("Previous photo (P)"))
        self.next_btn = button("", "flat", "next", lambda: self._step(1), tr("Next photo (N)"))
        self.fit_btn = button("", "flat", "fit", self._fit, tr("Whole photo (F)"))
        self.overview_btn = button("", "flat", "image", None, tr("Overview of the whole photo (O)"))
        self.overview_btn.setCheckable(True)
        self.overview_btn.setChecked(True)
        self.overview_btn.toggled.connect(self.toggle_overview)
        for b in (self.remove_btn, self.prev_btn, self.next_btn, self.fit_btn, self.overview_btn):
            bar.addWidget(b)
        rl.addLayout(bar)
        self.hint = label("", "hint", wrap=True)
        rl.addWidget(self.hint)
        self.view = MarkView()
        self.view.placed.connect(self.place_mark)
        self.view.removed.connect(self.remove_mark)
        rl.addWidget(self.view, 1)
        rl.addWidget(label(tr("Drag to move the photo, scroll to zoom, right click to remove the mark. "
                              "N and P open the next and previous photo, F the whole photo, O the overview."),
                           "muted", wrap=True))
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 5)
        split.setSizes([540, 860])
        self.split = split
        lay.addWidget(split, 1)
        for key, slot in (("N", lambda: self._step(1)), ("P", lambda: self._step(-1)), ("F", self._fit),
                          ("O", self.overview_btn.toggle),
                          (QKeySequence.Delete, self.remove_mark), ("Backspace", self.remove_mark)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._poll_meta)
        self._update()

    # -- project ---------------------------------------------------------------------
    @staticmethod
    def _path(cfg, p) -> Path | None:
        if not p:
            return None
        p = Path(p)
        return p if p.is_absolute() else cfg.base_dir / p

    def _image_root(self, cfg, outputs) -> Path:
        """Folder the photo names are relative to (the JPEG copies when HEIC/RAW photos were converted)."""
        p = outputs.get("images")
        if p and Path(p).is_file():
            try:
                from topolux.core.model import ImageSet

                root = ImageSet.load(Path(p)).root
                if root and Path(root).is_dir():
                    return Path(root)
            except Exception:  # noqa: BLE001
                pass
        return cfg.image_dir

    def control_crs(self, cfg=None) -> str | None:
        cfg = cfg or self.cfg
        return cfg.control.crs or cfg.crs.target if cfg else None

    def set_project(self, cfg, outputs: dict | None = None, reload: bool = True):
        """Show the control points of ``cfg``; ``outputs`` (the project's artifacts) give the aligned model."""
        from topolux.georef.marking import MarkingSession
        from topolux.gui import data

        self.cfg = cfg
        self.outputs = dict(outputs or {})
        self.accuracy = {}
        acc = self.outputs.get("accuracy_final") or self.outputs.get("accuracy")
        if acc and Path(acc).is_file():
            import json

            try:
                self.accuracy = json.loads(Path(acc).read_text())
            except (OSError, ValueError):
                self.accuracy = {}
        if cfg is None:
            self.session = None
            self._update()
            return
        if reload or self.session is None:
            if self.session is not None and self.session.dirty:
                self.save()
            try:
                self._columns_file = None
                self.session = MarkingSession.open(
                    self._image_root(cfg, self.outputs), self._path(cfg, cfg.control.file),
                    self._path(cfg, cfg.control.observations), self.control_crs(cfg),
                    model_dir=data.model_dir(self.outputs), columns=cfg.control.columns)
            except Exception as exc:  # noqa: BLE001 - a broken file is shown, not raised
                from topolux.georef.marking import MarkingSession as MS
                from topolux.io.control import ColumnsError

                log.warning("cannot read the control points: %s", exc)
                self.session = MS.open(self._image_root(cfg, self.outputs), model_dir=data.model_dir(self.outputs))
                if isinstance(exc, ColumnsError):
                    self._columns_file = self._path(cfg, cfg.control.file)
                    self.sub.setText(tr("Topolux could not tell the columns of {f} apart. Choose which column "
                                        "holds the name and each coordinate.", f=self._columns_file.name))
                else:
                    self.sub.setText(tr("Could not read the control points: {e}", e=exc))
            self._image_cache = None
            self._start_meta()
        self._fill_points()
        self._update()

    def set_running(self, running: bool):
        self.running = running
        self._update()

    def set_paused(self, paused: bool):
        self.paused = paused
        self._update()

    def _start_meta(self):
        if self.session is None or self.session.recon is not None and self.session.recon.frame.is_georeferenced:
            return
        s = self.session
        self._meta = _pool.submit(s.load_metadata)
        self.timer.start()

    def _poll_meta(self):
        if self._meta is None or not self._meta.done():
            return
        self.timer.stop()
        self._meta = None
        self._fill_points()
        self._fill_photos()

    def wait_metadata(self, timeout: float = 30.0):
        if self._meta is not None:
            self._meta.result(timeout)
            self._poll_meta()

    # -- tables ----------------------------------------------------------------------
    def _residuals(self) -> dict[str, dict]:
        from topolux.georef.accuracy import point_rows

        return {r["name"]: r for r in point_rows(self.accuracy)}

    def _fill_points(self):
        s = self.session
        self._filling = True
        t = self.table
        keep = self.point
        t.setRowCount(0)
        self._check = {}
        if s is not None:
            res = self._residuals()
            chk = self._check = s.check_points() if s.recon is not None else {}
            suspects = set(chk.get("suspects") or ())
            names = sorted(s.points, key=lambda n: (ROLE_ORDER.get(s.points[n].role, 3), n))
            t.setRowCount(len(names))
            c = theme.colors()
            for i, n in enumerate(names):
                p = s.points[n]
                it = QTableWidgetItem(n)
                it.setData(Qt.UserRole, n)
                if p.surveyed:
                    it.setToolTip(tr("Accuracy X {x}, Y {y}, Z {z}", x=_m(p.sigma[0]), y=_m(p.sigma[1]),
                                     z=_m(p.sigma[2])))
                else:
                    it.setToolTip(tr("No coordinates: a tie point that only ties the photos"))
                    f = it.font()
                    f.setItalic(True)
                    it.setFont(f)
                if n in suspects:
                    it.setIcon(icons.icon("alert", c.danger, 16))
                    it.setForeground(QColor(c.danger))
                    it.setToolTip(self._suspect_text(n))
                t.setItem(i, C_NAME, it)
                for j, v in zip((C_X, C_Y, C_Z), p.xyz):
                    xi = QTableWidgetItem(f"{v:.3f}" if p.surveyed else "–")
                    xi.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if p.surveyed:
                        xi.setToolTip(tr("Double-click to change"))
                    else:
                        xi.setFlags(xi.flags() & ~Qt.ItemIsEditable)
                        xi.setForeground(QColor(c.muted))
                        xi.setToolTip(tr("A tie point has no coordinates; use Edit point to give it some"))
                    t.setItem(i, j, xi)
                role = QComboBox()
                if p.surveyed:
                    role.addItem(tr("Control"), "gcp")
                    role.addItem(tr("Check"), "cp")
                role.addItem(tr("Tie point"), "mtp")
                role.setCurrentIndex(max(0, role.findData(p.role)))
                role.setEnabled(p.surveyed)
                role.currentIndexChanged.connect(lambda _i, name=n, w=role: self.set_role(name, w.currentData()))
                t.setCellWidget(i, C_ROLE, role)
                k = len(s.marks_of(n))
                mk = QTableWidgetItem(str(k))
                mk.setFlags(mk.flags() & ~Qt.ItemIsEditable)
                mk.setTextAlignment(Qt.AlignCenter)
                if k < 2:
                    mk.setForeground(QColor(c.warn))
                    mk.setToolTip(tr("Mark the point in at least two photos"))
                else:
                    errs = s.mark_errors(n) if s.recon is not None else {}
                    bad = [img for img, ch in s.check_marks(n).items() if ch.flagged] if s.recon is not None else []
                    if bad:
                        mk.setForeground(QColor(c.danger))
                        mk.setToolTip(tr("A mark of this point disagrees with the others: {i}", i=", ".join(bad)))
                    elif errs:
                        mk.setToolTip(tr("Largest mark error {e} px", e=f"{max(errs.values()):.1f}"))
                t.setItem(i, C_PHOTOS, mk)
                r = res.get(n)
                for j, key in ((C_EXY, "dxy"), (C_EZ, "dz")):
                    v = QTableWidgetItem(_m(r[key]) if r else "–")
                    v.setFlags(v.flags() & ~Qt.ItemIsEditable)
                    v.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if n in suspects:
                        v.setForeground(QColor(c.danger))
                        v.setToolTip(self._suspect_text(n))
                    elif r:
                        v.setToolTip(tr("After the last run"))
                    t.setItem(i, j, v)
            t.resizeRowsToContents()
        self._filling = False
        if keep and s is not None and keep in s.points:
            self.select_point(keep)
        elif s is not None and s.points:
            self.select_point(sorted(s.points, key=lambda n: (ROLE_ORDER.get(s.points[n].role, 3), n))[0])
        else:
            self.point = None
            self._fill_photos()
        self._fill_summary()

    def _fill_summary(self):
        s = self.session
        if s is None or not s.points:
            self.sub.setText(tr("Mark ground control and check points in the photos."))
            self.rmse.setText("")
            return
        n = s.summary()
        text = tr("{g} control and {c} check points; {u} marked in two or more photos, {m} marks in all.",
                  g=n["gcp"], c=n["cp"], u=n["usable"], m=n["marks"])
        if n.get("mtp"):
            text += " " + tr("{t} tie points.", t=n["mtp"])
        self.sub.setText(text)
        parts = []
        for role, title in (("gcp", tr("Ground control points")), ("cp", tr("Check points"))):
            st = self.accuracy.get(f"{role}_stats") or {}
            if st.get("n"):
                parts.append(tr("{t}: RMSE XY {xy}, Z {z} ({n} points)", t=title, xy=_m(st["rmse_xy"]),
                                z=_m(st["rmse_z"]), n=st["n"]))
        text = (tr("Last run") + " · " + "  ·  ".join(parts) if parts else
                tr("The errors show here after processing."))
        chk = getattr(self, "_check", None) or {}
        off = s.height_offset() if s.recon is not None and s.recon.frame.is_georeferenced else None
        if off is not None and abs(off[0]) >= 1.0 and off[2] >= 2:
            text += "\n" + (tr("Before any mark, the model's ground is {d} higher than the surveyed heights; the "
                                "predicted places allow for this.", d=_m(off[0])) if off[0] > 0 else
                             tr("Before any mark, the model's ground is {d} lower than the surveyed heights; the "
                                "predicted places allow for this.", d=_m(-off[0])))
        if chk.get("suspects"):
            text += "\n" + tr("Some points do not fit the others: {p}. Until their marks are right, the errors "
                               "above are spread over all points.", p=", ".join(chk["suspects"]))
        elif chk.get("agree") is False:
            text += "\n" + tr("The marked points do not agree with each other. Check that each point is marked on "
                               "its own target, in every photo.")
        self.rmse.setText(text)
        self.export_btn.setEnabled(bool(parts))

    def _suspect_text(self, name: str) -> str:
        e = ((getattr(self, "_check", None) or {}).get("errors") or {}).get(name)
        return tr("This point does not fit the other marked points: they place it {d} away. Its marks may be on "
                  "another target or under another point's name.", d=_m(e) if e is not None else "?")

    def select_point(self, name: str):
        for i in range(self.table.rowCount()):
            it = self.table.item(i, 0)
            if it is not None and it.data(Qt.UserRole) == name:
                self.table.selectRow(i)
                if self.point != name:
                    self._point_selected()
                return

    def _point_selected(self):
        if self._filling:
            return
        rows = self.table.selectionModel().selectedRows()
        name = self.table.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None
        changed = name != self.point
        self.point = name
        self._fill_photos(keep=not changed)

    def _photo_rows(self) -> list[tuple[str, tuple | None, tuple | None, str, float | None]]:
        """(image, mark, prediction, source, radius) for the selected point: marked photos, then suggestions."""
        s = self.session
        if s is None or self.point is None:
            return []
        marks = s.marks_of(self.point)
        rows = [(img, uv, None, "mark", None) for img, uv in sorted(marks.items())]
        if self._reading() and not self.all_photos.isChecked():
            return rows  # the photo positions are still being read: no list of every photo meanwhile
        sug = s.suggestions(self.point)
        rows += [(x.image, None, x.uv, x.source, x.radius) for x in sug]
        if self.all_photos.isChecked() or not sug:
            have = {r[0] for r in rows}
            rows += [(n, None, None, "", None) for n in sorted(s.photos) if n not in have]
        return rows

    def _reading(self) -> bool:
        """The photo tags are being read for the suggestions before an alignment."""
        return self._meta is not None and self.session is not None and self.session.recon is None

    def photo_note_text(self) -> str:
        """How the photos of the selected point are found before an alignment ("" once aligned)."""
        s = self.session
        if s is None or s.recon is not None or self.point is None or self.point not in s.points:
            return ""
        p = self.point
        later = tr("Processing stops after the alignment so you can mark the points with close expected "
                   "positions; \"Find the points in the photos\" aligns them now.")
        if self._reading():
            return tr("Reading the positions of the {n} photos…", n=len(s.photos))
        problem = s.gps_problem(p)
        if problem == "tie":
            return tr("{p} has no coordinates, so the photos that show it are found only after the alignment "
                      "and your first mark. All photos are listed.", p=p) + " " + later
        if problem == "crs":
            return tr("The coordinate system of the points is not set, so the photo positions cannot place "
                      "{p}. All photos are listed.", p=p) + " " + later
        if problem == "positions":
            return tr("The photos have no GPS positions, so they cannot be ranked for {p}. All photos are "
                      "listed.", p=p) + " " + later
        if problem == "far":
            return tr("No photo position is near {p}: check its coordinates and their coordinate system. All "
                      "photos are listed.", p=p) + " " + later
        return tr("Before the alignment the photos are found from their GPS positions only, nearest first, and "
                  "the dashed cross is a rough estimate.") + " " + later

    def _mark_checks(self) -> dict:
        s = self.session
        if s is None or self.point is None or self.point not in s.points:
            return {}
        if self._checks is None or self._checks[0] != self.point:
            self._checks = (self.point, s.check_marks(self.point))
        return self._checks[1]

    def _fill_photos(self, keep: bool = True):
        c = theme.colors()
        cur = self.image if keep else None
        self.photos.blockSignals(True)
        self.photos.clear()
        self._checks = None
        rows = self._photo_rows()
        checks = self._mark_checks()
        note = self.photo_note_text()
        self.photo_note.setText(note)
        self.photo_note.setVisible(bool(note))
        src_text = {"marks": tr("from your marks"), "ray": tr("from your first mark"),
                    "model": tr("from the aligned model"),
                    "gps": tr("from the photo GPS")}
        pick = None
        for img, mark, guess, src, radius in rows:
            it = QListWidgetItem(img)
            it.setData(Qt.UserRole, (img, mark, guess))
            it.setData(Qt.UserRole + 1, radius)
            it.setData(Qt.UserRole + 2, src)
            if mark is not None:
                ch = checks.get(img)
                if ch is not None and ch.error is not None:
                    it.setText(f"{img}   ·   {ch.error:.1f} px")
                if ch is not None and ch.flagged:
                    it.setIcon(icons.icon("alert", c.danger, 16))
                    it.setForeground(QColor(c.danger))
                    it.setToolTip(self._check_text(ch))
                else:
                    it.setIcon(icons.icon("check", c.ok, 16))
                    tip = tr("Marked")
                    if ch is not None and ch.deviation is not None:
                        tip += " · " + tr("{d} px from the expected position", d=f"{ch.deviation:.1f}")
                    it.setToolTip(tip)
            elif guess is not None:
                it.setIcon(icons.icon("target", c.warn, 16))
                tip = tr("Expected position {s}", s=src_text.get(src, ""))
                if radius:
                    tip += " · " + tr("within {r} px", r=f"{radius:.0f}")
                it.setToolTip(tip)
            else:
                it.setIcon(icons.icon("circle", c.muted, 16))
            self.photos.addItem(it)
            if img == cur:
                pick = it
        self.photos.blockSignals(False)
        if pick is None and self.photos.count():
            # first photo that still needs a mark, else the first one
            pick = next((self.photos.item(i) for i in range(self.photos.count())
                         if self.photos.item(i).data(Qt.UserRole)[1] is None), self.photos.item(0))
        if pick is not None:
            self.photos.setCurrentItem(pick)
            self._photo_selected(pick, None, zoom=not keep or self.image != pick.data(Qt.UserRole)[0])
        else:
            self.image = None
            self.view.clear()
            self.view.overview.set_image(QImage())
            self.view.set_marks(None, None)
            self.photo_title.setText("")
        self._update()

    @staticmethod
    def _check_text(ch) -> str:
        d = f"{ch.deviation:.0f}"
        if ch.others:
            return tr("This mark is {d} px from where the other marks put the point; one of them is probably on "
                      "another target.", d=d)
        return tr("This mark is {d} px from the expected position, outside the shaded circle; check that it is "
                  "on the right target.", d=d)

    def _photo_selected(self, item, _prev=None, zoom: bool = True):
        if item is None or self.session is None:
            return
        img, mark, guess = item.data(Qt.UserRole)
        radius = item.data(Qt.UserRole + 1)
        same = img == self.image
        self.image = img
        n = self.photos.row(item) + 1
        self.photo_title.setText(f"{img}   ·   {n} / {self.photos.count()}")
        if not same:
            ph = self.session.photos.get(img)
            if self._image_cache is None or self._image_cache[0] != img:
                q = load_image(ph.path) if ph is not None else QImage()
                self._image_cache = (img, q)
            self.view.show_image(self._image_cache[1])
        line = None
        if mark is None and self.point is not None:
            try:
                line = self.session.epipolar(self.point, img)
            except Exception as exc:  # noqa: BLE001 - a failed line only loses the drawing
                log.debug("no line of sight for %s in %s: %s", self.point, img, exc)
        self.view.set_marks(mark, guess, radius, line)
        target = mark or guess
        if zoom or not same:
            if target is not None:
                span = ZOOM_SPAN if mark is not None or not radius else max(ZOOM_SPAN, 2.6 * float(radius))
                self.view.zoom_to(target, span)
            elif line is not None:
                self.view.zoom_to_rect(self._line_rect(line))
            else:
                self.view._fit = True
                self.view.fit()
        self._update()

    def _line_rect(self, line) -> QRectF:
        """Bounding box of the part of a line inside the photo."""
        pm = self.view.item.pixmap()
        w, h = pm.width() or 1, pm.height() or 1
        xs = [min(max(float(u), 0.0), w) for u, _ in line]
        ys = [min(max(float(v), 0.0), h) for _, v in line]
        return QRectF(min(xs), min(ys), max(max(xs) - min(xs), 1.0), max(max(ys) - min(ys), 1.0))

    def _source(self) -> str:
        it = self.photos.currentItem()
        return (it.data(Qt.UserRole + 2) or "") if it is not None else ""

    def toggle_overview(self, on: bool):
        self.view.overview.enabled = bool(on)
        self.view.overview.refresh()

    def _step(self, d: int):
        n = self.photos.count()
        if not n:
            return
        i = (self.photos.currentRow() + d) % n
        self.photos.setCurrentRow(i)

    def _fit(self):
        self.view._fit = True
        self.view.fit()

    # -- editing ---------------------------------------------------------------------
    def place_mark(self, u: float, v: float):
        if self.session is None or self.point is None or self.image is None or self.running:
            return
        self.session.set_mark(self.point, self.image, (u, v))
        self.save()
        self._refresh_after_edit()
        cur = self.photos.currentRow()
        # go on with the next photo that is not marked yet
        for i in range(self.photos.count()):
            j = (cur + 1 + i) % self.photos.count()
            if self.photos.item(j).data(Qt.UserRole)[1] is None:
                self.photos.setCurrentRow(j)
                break

    def remove_mark(self):
        if self.session is None or self.point is None or self.image is None or self.running:
            return
        if (self.point, self.image) not in self.session.marks:
            return
        self.session.remove_mark(self.point, self.image)
        self.save()
        self._refresh_after_edit()

    def _refresh_after_edit(self):
        row = self.table.currentRow()
        self._fill_points()
        if row >= 0:
            self.table.selectRow(row)
        self._fill_photos()

    def set_role(self, name: str, role: str):
        if self.session is None or self._filling or self.session.points[name].role == role:
            return
        self.session.set_role(name, role)
        self.save()
        self._fill_summary()

    def _point_menu(self, pos):
        it = self.table.itemAt(pos)
        if it is None or self.session is None:
            return
        name = self.table.item(it.row(), C_NAME).data(Qt.UserRole)
        m = QMenu(self)
        edit = m.addAction(tr("Edit point {p}…", p=name))
        remove = m.addAction(tr("Remove point {p}…", p=name))
        if self.running:
            edit.setEnabled(False)
            remove.setEnabled(False)
        a = m.exec(self.table.viewport().mapToGlobal(pos))
        if a == edit:
            self.edit_point_dialog(name)
        elif a == remove:
            k = len(self.session.marks_of(name))
            text = (tr("Remove {p} and its marks in {n} photos?", p=name, n=k) if k else
                    tr("Remove {p}?", p=name))
            if QMessageBox.question(self, "Topolux", text) == QMessageBox.Yes:
                self.remove_point(name)

    def _show_table_error(self, text: str = ""):
        self.table_msg.setText(text)
        self.table_msg.setVisible(bool(text))

    def _cell_edited(self, item):
        """A name or a coordinate typed in the table; applied once the editor has closed."""
        if self._filling or self.session is None:
            return
        name_item = self.table.item(item.row(), C_NAME)
        if name_item is None:
            return
        name = name_item.data(Qt.UserRole)
        col, text = item.column(), item.text()
        if col == C_NAME:
            QTimer.singleShot(0, lambda: self.edit_point(name, new_name=text))
        elif col in (C_X, C_Y, C_Z) and name in self.session.points:
            try:
                v = parse_number(text)
            except ValueError:
                v = None
            if v is None:
                self._show_table_error(tr("Type a number for {a} of {p}.", a="XYZ"[col - C_X], p=name))
                QTimer.singleShot(0, self._fill_points)
                return
            xyz = list(self.session.points[name].xyz)
            xyz[col - C_X] = v
            QTimer.singleShot(0, lambda: self.edit_point(name, xyz=xyz))

    def edit_point(self, name: str, **changes) -> str | None:
        """Change a point (new_name, xyz, sigma, role) and save; returns its name, or None if refused."""
        if self.session is None or self.running or name not in self.session.points:
            return None
        new_name = changes.get("new_name")
        if new_name is not None:
            new_name = new_name.strip()
            err = (tr("Give the point a name.") if not new_name else
                   tr("A point named {p} exists.", p=new_name) if new_name != name and new_name in self.session.points
                   else "")
            if err:
                self._show_table_error(err)
                self._fill_points()
                return None
        try:
            new = self.session.edit_point(name, **changes)
        except ValueError as exc:
            self._show_table_error(str(exc))
            self._fill_points()
            return None
        self._show_table_error()
        if self.point == name:
            self.point = new
        self.save()
        self._fill_points()
        self.select_point(new)
        self._fill_photos()
        return new

    def edit_point_dialog(self, name: str):
        if self.session is None or self.running:
            return
        dlg = PointDialog(self, self.session.points[name], self.session.crs or self.control_crs(),
                          self.session.points)
        if dlg.exec() and dlg.values:
            v = dlg.values
            self.edit_point(name, new_name=v["name"], xyz=v["xyz"], sigma=v["sigma"], role=v["role"])

    def new_point(self, values: dict | None = None) -> str | None:
        """A surveyed point typed by hand; asks for it when not given. Selected so it can be marked at once."""
        if self.session is None or self.cfg is None or self.running:
            return None
        if values is None:
            dlg = PointDialog(self, None, self.session.crs or self.control_crs(), self.session.points)
            if not dlg.exec() or not dlg.values:
                return None
            values = dlg.values
        if values["name"].strip() in self.session.points:
            self._show_table_error(tr("A point named {p} exists.", p=values["name"].strip()))
            return None
        try:
            name = self.session.add_point(values["name"], values["xyz"], values.get("sigma"),
                                          values.get("role", "gcp"))
        except ValueError as exc:
            self._show_table_error(str(exc))
            return None
        self._show_table_error()
        if not self.session.crs:
            self.session.crs = self.control_crs()
        self.save()
        self._fill_points()
        self._update()
        self.select_point(name)
        return name

    def add_tie_point(self) -> str | None:
        """New manual tie point, selected so that it can be marked at once."""
        if self.session is None or self.cfg is None or self.running:
            return None
        name = self.session.add_tie_point()
        if not self.session.crs:
            self.session.crs = self.control_crs()
        self.save()
        self._fill_points()
        self._update()
        self.select_point(name)
        return name

    def remove_point(self, name: str):
        if self.session is None or self.running:
            return
        self.session.remove_point(name)
        self.save()
        self._fill_points()

    def pick_columns(self):
        """The project's points file has columns Topolux cannot name: ask for them and import the points."""
        if self._columns_file is None or self.cfg is None or self.running:
            return
        path = self._columns_file
        self.import_points(path, ask=True)
        if self.session is not None and self.session.points:
            self._columns_file = None
            self._update()

    def import_points(self, path=None, crs: str | None = None, ask: bool = False, columns=None):
        """Read points from a file; asks for the file, its columns when the header cannot be read, and its
        coordinate system when not given (``ask``: ask for the system of a given file too)."""
        from topolux.io.control import ColumnsError, read_control

        if self.cfg is None or self.running:
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("Import points"), str(self.cfg.base_dir),
                                                  tr("Point files (*.csv *.txt);;All files (*)"))
            if not path:
                return
            ask = True
        if columns is None:
            try:
                read_control(path, None)
            except ColumnsError:
                from topolux.gui.columns import ask_columns

                columns = ask_columns(self, path)
                if columns is None:
                    return
            except Exception:  # noqa: BLE001 - reported below by the import itself
                pass
        if ask:
            crs = self._ask_crs(path, columns)
            if crs is False:
                return
        try:
            n = self.session.import_points(path, crs=crs or None, columns=columns)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Topolux", tr("Could not read the points:\n{e}", e=exc))
            return
        if not self.session.crs:
            self.session.crs = self.control_crs()
        self.save()
        self._fill_points()
        self.sub.setText(tr("{n} points read from {f}.", n=n, f=Path(path).name) + " " + self.sub.text())

    def _ask_crs(self, path, columns=None):
        """The coordinate system of a points file: a guess from the photo positions, confirmed by the user."""
        from topolux.gui import scan
        from topolux.gui.crs import CrsDialog
        from topolux.io.control import read_control

        guess = None
        lat = lon = None
        try:
            pts = read_control(path, None, columns=columns).points
            self.wait_metadata(10)
            gps = [(p.lat, p.lon) for p in self.session.photos.values() if p.lat is not None]
            if gps:
                lat, lon = gps[0]
            guess = scan.guess_control_crs([p.xyz for p in pts.values()], gps)
        except Exception:  # noqa: BLE001 - the dialog still opens
            pass
        dlg = CrsDialog(self, guess or self.control_crs(), lat, lon, tr("System of the control points"))
        if not dlg.exec():
            return False
        return dlg.code

    def files(self) -> tuple[Path, Path]:
        """Where the points and the marks are saved: the project's own CSV files beside topolux.toml."""
        return self.cfg.base_dir / POINTS_FILE, self.cfg.base_dir / MARKS_FILE

    def save(self):
        if self.session is None or self.cfg is None:
            return
        pts, obs = self.files()
        try:
            self.session.save(pts, obs)
        except OSError as exc:
            QMessageBox.warning(self, "Topolux", tr("Could not save the control points:\n{e}", e=exc))
            return
        crs = self.session.crs
        if crs == self.cfg.crs.target:
            crs = None if not self.cfg.control.crs else crs
        if (self._path(self.cfg, self.cfg.control.file) != pts
                or self._path(self.cfg, self.cfg.control.observations) != obs or (crs or None) != self.cfg.control.crs):
            self.files_changed.emit(pts, obs, crs)

    def export_accuracy(self, path=None):
        from topolux.georef.accuracy import write_accuracy_csv

        if not self.accuracy:
            return
        if path is None:
            start = (self.cfg.workdir if self.cfg else Path.home()) / "accuracy.csv"
            path, _ = QFileDialog.getSaveFileName(self, tr("Save accuracy table"), str(start), tr("CSV (*.csv)"))
            if not path:
                return
        write_accuracy_csv(path, self.accuracy)

    def _update(self):
        s = self.session
        has = s is not None and bool(s.points)
        self.empty.setVisible(not has and self.cfg is not None)
        self.pause_bar.setVisible(self.paused and self.cfg is not None)
        self.continue_btn.setEnabled(not self.running)
        self.split.setVisible(has)
        self.import_btn.setEnabled(self.cfg is not None and not self.running)
        self.columns_btn.setVisible(self._columns_file is not None and self.cfg is not None)
        self.columns_btn.setEnabled(not self.running)
        self.tie_btn.setEnabled(self.cfg is not None and s is not None and not self.running)
        self.new_btn.setEnabled(self.cfg is not None and s is not None and not self.running)
        aligned = s is not None and s.recon is not None
        self.align_btn.setVisible(not aligned)
        self.realign_btn.setVisible(aligned)
        for btn in (self.align_btn, self.realign_btn):
            btn.setEnabled(has and not self.running)
        marked = s is not None and (self.point, self.image) in s.marks
        self.remove_btn.setEnabled(marked and not self.running)
        for b in (self.prev_btn, self.next_btn):
            b.setEnabled(self.photos.count() > 1)
        self.export_btn.setEnabled(bool(self.accuracy.get("gcp_residuals") or self.accuracy.get("cp_residuals")))
        self.hint.setText(self.hint_text())

    def hint_text(self) -> str:
        """What a click in the photo does now, for the selected point and photo."""
        s = self.session
        if s is None or self.point is None or self.point not in s.points:
            return tr("Select a point in the table to mark it in the photos.")
        if self.running:
            return tr("Marking is paused while processing runs.")
        if self.image is None:
            return tr("No photo to show for {p}.", p=self.point)
        p = self.point
        if (p, self.image) in s.marks:
            text = tr("{p} is marked in this photo. Click again to move the mark, right click to remove it.", p=p)
            ch = self._mark_checks().get(self.image)
            if ch is not None and ch.flagged:
                text = self._check_text(ch) + " " + text
            return text
        guess = self.view.guess.isVisible()
        if s.points[p].role == "mtp":
            text = tr("Click the same spot of tie point {p} in this photo to mark it.", p=p)
        else:
            text = tr("Click the centre of the target of {p} in this photo to mark it.", p=p)
        src = self._source()
        if guess and src == "marks":
            text += " " + tr("The dashed cross is where your marks put it; it should be inside the shaded circle.")
        elif guess and self.view.area.isVisible():
            text += " " + tr("The dashed cross is only an estimate from the photo positions; the point should be "
                             "inside the shaded circle. Look for the target there.")
        elif guess:
            text += " " + tr("The dashed circle shows where it is expected.")
        if self.view.line.isVisible():
            text += " " + tr("The dashed line is the line of sight through your first mark: the point lies on it.")
        return text
