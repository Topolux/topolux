"""Results page: the quality figures that matter, control point residuals and the output files."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import data, icons, theme
from topolux.gui.i18n import duration, number, tr
from topolux.gui.volume_card import VolumeCard
from topolux.gui.widgets import Card, StatCard, button, label

# artifact -> (title, icon); anything else is listed under its own key
OUTPUT_TITLES = {
    "ortho": ("Orthomosaic (GeoTIFF)", "map"),
    "ortho_sources": ("Photo of each orthomosaic cell (GeoTIFF)", "layers"),
    "dsm": ("Surface model, DSM (GeoTIFF)", "layers"),
    "dtm": ("Terrain model, DTM (GeoTIFF)", "layers"),
    "dense_las": ("Point cloud (LAS)", "cube"),
    "classified_las": ("Classified point cloud (LAS)", "cube"),
    "ground_las": ("Ground points (LAS)", "cube"),
    "dense_cloud": ("Point cloud (PLY, local)", "cube"),
    "mesh": ("Textured 3D mesh (OBJ)", "cube"),
    "mesh_ply": ("3D mesh (PLY)", "cube"),
    "report": ("Quality report (HTML)", "report"),
    "report_pdf": ("Quality report (PDF)", "report"),
    "control": ("Control points (JSON)", "target"),
    "accuracy_final": ("Accuracy figures (JSON)", "check"),
    "accuracy": ("Accuracy before adjustment (JSON)", "check"),
    "oriented": ("Adjusted camera model", "camera"),
    "georef": ("Georeferenced camera model", "camera"),
    "sparse": ("Camera model from SfM", "camera"),
    "frames": ("Video key frames (JSON)", "image"),
    "contours": ("Contour lines (GeoPackage)", "layers"),
    "contours_dxf": ("Contour lines (DXF)", "layers"),
    "tiles3d": ("Web 3D files: GLB and 3D Tiles (list)", "cube"),
}
THUMBS = 6  # key frames shown per video
HIDDEN = {"images", "sfm_info", "dsm_grid", "dtm_grid"}


def _m(v) -> str:
    if v is None:
        return "–"
    v = float(v)
    if abs(v) < 0.1:
        return f"{v * 100:.1f} cm"
    return f"{v:.2f} m"


def video_frames(outputs: dict) -> list[dict]:
    """Rows of the ``frames`` stage (one per video) with the key frame files, oldest first."""
    import json

    p = outputs.get("frames")
    if not p or not Path(p).is_file():
        return []
    try:
        rows = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    for r in rows:
        folder = Path(r.get("folder", ""))
        r["files"] = sorted(folder.glob("*.jpg")) if folder.is_dir() else []
    return rows


def pdf_report(report_path) -> Path | None:
    """The PDF written next to the HTML quality report, when there is one."""
    if not report_path:
        return None
    p = Path(report_path).with_name("report.pdf")
    return p if p.is_file() else None


def _stats(metrics: dict, key: str) -> dict | None:
    for sec in ("adjust", "georef"):
        s = (metrics.get(sec) or {}).get(key)
        if s and s.get("n"):
            return s
    return None


class ReportPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.report_path: Path | None = None
        self.pdf_path: Path | None = None
        self.workdir: Path | None = None
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("page")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(14)
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.addWidget(label(tr("Results"), "title"))
        self.sub = label("", "muted")
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        self.folder_btn = button(tr("Open output folder"), "flat", "folder", self.open_folder)
        self.pdf_btn = button(tr("Open PDF report"), "flat", "report", self.open_pdf)
        self.html_btn = button(tr("Open full report"), "primary", "report", self.open_report)
        head.addWidget(self.folder_btn)
        head.addWidget(self.pdf_btn)
        head.addWidget(self.html_btn)
        lay.addLayout(head)
        self.empty = label(tr("Results show here after the first processing run."), "muted")
        lay.addWidget(self.empty)
        self.grid = QGridLayout()
        self.grid.setSpacing(12)
        self.cards = {
            "aligned": StatCard(tr("Photos aligned"), "camera"),
            "reproj": StatCard(tr("Reprojection error"), "target"),
            "gcp": StatCard(tr("Control point error"), "pin"),
            "cp": StatCard(tr("Check point error"), "check"),
            "gsd": StatCard(tr("Ground sample distance"), "layers"),
            "area": StatCard(tr("Area"), "map"),
        }
        for i, c in enumerate(self.cards.values()):
            self.grid.addWidget(c, i // 3, i % 3)
        lay.addLayout(self.grid)
        self.warn_card = Card(tr("Worth a look"))
        self.warn_text = label("", "warn", wrap=True)
        self.warn_card.add(self.warn_text)
        lay.addWidget(self.warn_card)
        self.cp_card = Card(tr("Control and check points"),
                           tr("Difference between the surveyed and the computed position"))
        self.cp_table = QTableWidget(0, 7)
        self.cp_table.setHorizontalHeaderLabels([tr("Point"), tr("Use"), "ΔX", "ΔY", "ΔZ", tr("3D"), tr("Photos")])
        self.cp_table.verticalHeader().setVisible(False)
        self.cp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cp_table.setSelectionMode(QTableWidget.NoSelection)
        self.cp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cp_table.setMinimumHeight(140)
        self.cp_card.add(self.cp_table)
        lay.addWidget(self.cp_card)
        self.frames_card = Card(tr("Key frames from video"),
                                tr("Sharp frames Topolux picked as the camera moved; they are used like photos."))
        self.frames_box = QVBoxLayout()
        self.frames_box.setSpacing(10)
        self.frames_card.add(self.frames_box)
        lay.addWidget(self.frames_card)
        self.volume = VolumeCard()
        lay.addWidget(self.volume)
        out = Card(tr("Files"), tr("Double-click a file to open it"))
        self.outputs = QListWidget()
        self.outputs.setIconSize(QSize(18, 18))
        self.outputs.setMinimumHeight(220)
        self.outputs.itemDoubleClicked.connect(lambda it: self._open(it.data(Qt.UserRole)))
        out.add(self.outputs)
        lay.addWidget(out)
        self.timing = label("", "muted", wrap=True)
        lay.addWidget(self.timing)
        lay.addStretch(1)
        self.set_results({}, None)

    def set_results(self, outputs: dict, workdir: Path | None, project=None):
        self.workdir = workdir
        self.volume.set_project(project, outputs)
        self.report_path = outputs.get("report")
        self.html_btn.setEnabled(self.report_path is not None)
        self.pdf_path = pdf_report(self.report_path)
        self.pdf_btn.setVisible(self.pdf_path is not None)
        if self.pdf_path is not None:
            outputs = {**outputs, "report_pdf": self.pdf_path}
        self.folder_btn.setEnabled(workdir is not None)
        rep = data.report_data(workdir) if workdir else {}
        m = rep.get("metrics", {})
        has = bool(m)
        self.empty.setVisible(not has and not outputs)
        for c in self.cards.values():
            c.setVisible(has)
        self.sub.setText(tr("Processed {when} with Topolux {v}", when=rep.get("created", ""), v=rep.get("version", ""))
                         if has else "")
        if has:
            self._fill_cards(m)
        warns = [str(w) for w in rep.get("warnings", [])]
        self.warn_card.setVisible(bool(warns))
        self.warn_text.setText("\n".join("• " + w for w in warns))
        self._fill_points(rep.get("georef", {}))
        self._fill_frames(video_frames(outputs))
        self.outputs.clear()
        c = theme.colors()
        for key, path in sorted(outputs.items(), key=lambda kv: (kv[0] not in OUTPUT_TITLES, kv[0])):
            if key in HIDDEN:
                continue
            title, ico = OUTPUT_TITLES.get(key, (key, "file"))
            it = QListWidgetItem(icons.icon(ico, c.muted), f"{tr(title)}    {Path(path).name}")
            it.setToolTip(str(path))
            it.setData(Qt.UserRole, str(path))
            self.outputs.addItem(it)
        t = rep.get("timings") or {}
        self.timing.setText(tr("Processing time {t}", t=duration(sum(t.values()))) if t else "")

    def _fill_cards(self, m: dict):
        imp, sfm = m.get("import", {}), m.get("sfm", {})
        n, reg = imp.get("images") or sfm.get("images"), sfm.get("registered")
        if reg is not None and n:
            ok = reg == n
            self.cards["aligned"].set(f"{reg} / {n}", tr("All photos aligned") if ok
                                      else tr("{k} photos could not be aligned", k=n - reg), "ok" if ok else "warn")
        else:
            self.cards["aligned"].set("–")
        rms = (m.get("adjust") or {}).get("reprojection_rms_px") or (sfm.get("reprojection_px") or {}).get("rms")
        if rms is not None:
            self.cards["reproj"].set(f"{rms:.2f} px", tr("RMS on the photos; under 1 px is good"),
                                     "ok" if rms < 1 else "warn")
        else:
            self.cards["reproj"].set("–")
        for key, card, none_text in (("gcp_stats", "gcp", tr("No control points used")),
                                     ("cp_stats", "cp", tr("No check points"))):
            s = _stats(m, key)
            if s:
                self.cards[card].set(_m(s.get("rmse_xy")), tr("RMSE horizontal; vertical {z}  ·  {n} points",
                                                               z=_m(s.get("rmse_z")), n=s["n"]))
            else:
                self.cards[card].set("–", none_text, "muted")
        dsm, ortho = m.get("dsm", {}), m.get("ortho", {})
        gsd = dsm.get("gsd_m")
        res = ortho.get("resolution_m") or dsm.get("resolution_m")
        self.cards["gsd"].set(_m(gsd) if gsd else "–",
                              tr("Maps made at {r} per pixel", r=_m(res)) if res else "")
        area = dsm.get("area_m2")
        if area:
            txt = f"{area / 1e4:.2f} ha" if area >= 1e4 else f"{number(area)} m²"
            self.cards["area"].set(txt, tr("Height from {a} to {b}", a=f"{dsm.get('z_min', 0):.1f}",
                                           b=f"{dsm.get('z_max', 0):.1f} m") if "z_min" in dsm else "")
        else:
            self.cards["area"].set("–")

    def _fill_frames(self, rows: list[dict]):
        while self.frames_box.count():
            item = self.frames_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                lay = item.layout()
                while lay.count():
                    sub = lay.takeAt(0).widget()
                    if sub is not None:
                        sub.deleteLater()
        self.frames_card.setVisible(bool(rows))
        for r in rows:
            head = QHBoxLayout()
            name = Path(r.get("video", "")).name
            head.addWidget(label(tr("{v}: {n} key frames from {t}", v=name, n=r.get("frames", 0),
                                    t=duration(r.get("duration_s"))), "h2"), 1)
            folder = r.get("folder")
            if folder:
                head.addWidget(button(tr("Open frames"), "flat", "folder", lambda _=False, f=folder: self._open(f)))
            self.frames_box.addLayout(head)
            strip = QHBoxLayout()
            strip.setSpacing(6)
            files = r["files"]
            step = max(1, len(files) // THUMBS)
            for f in files[::step][:THUMBS]:
                th = QLabel()
                th.setToolTip(f.name)
                pm = QPixmap(str(f))
                if not pm.isNull():
                    th.setPixmap(pm.scaled(128, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                strip.addWidget(th)
            strip.addStretch(1)
            self.frames_box.addLayout(strip)

    def _fill_points(self, g: dict):
        rows = [(r, tr("control") if r.get("used", True) else tr("control, not held"))
                for r in g.get("gcp_residuals", [])]
        rows += [(r, tr("check")) for r in g.get("cp_residuals", [])]
        self.cp_card.setVisible(bool(rows))
        t = self.cp_table
        t.setRowCount(len(rows))
        for i, (r, role) in enumerate(rows):
            d3 = (r.get("dx", 0) ** 2 + r.get("dy", 0) ** 2 + r.get("dz", 0) ** 2) ** 0.5
            vals = [r.get("name", ""), role, _m(r.get("dx")), _m(r.get("dy")), _m(r.get("dz")), _m(d3),
                    str(r.get("views", ""))]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j >= 2:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setItem(i, j, it)
        t.resizeRowsToContents()
        t.setFixedHeight(min(420, t.horizontalHeader().sizeHint().height() + t.verticalHeader().length() + 14))

    def open_report(self):
        if self.report_path:
            self._open(self.report_path)

    def open_pdf(self):
        if self.pdf_path:
            self._open(self.pdf_path)

    def open_folder(self):
        if self.workdir:
            Path(self.workdir).mkdir(parents=True, exist_ok=True)
            self._open(self.workdir)

    @staticmethod
    def _open(p):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
