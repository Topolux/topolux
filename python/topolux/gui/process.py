"""Processing page: one row per stage with state, progress, time and an estimate of what is left."""

from __future__ import annotations

import time

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from topolux.gui import icons, theme
from topolux.gui.i18n import duration, tr
from topolux.gui.widgets import Card, Chip, Spinner, button, label

STAGE_TITLES = {
    "gnss": ("GNSS positions", "Solve the drone positions from raw GNSS data"),
    "import": ("Photos", "Read the photos, cameras and positions"),
    "control": ("Ground control", "Read GCP coordinates and image points"),
    "sfm": ("Alignment", "Match photos and find the camera poses"),
    "georef": ("Georeferencing", "Place the model in the target coordinate system"),
    "adjust": ("Bundle adjustment", "Refine cameras and lens with positions and GCPs"),
    "dense": ("Dense point cloud", "Depth maps and the fused point cloud"),
    "dsm": ("Surface model", "Digital surface model (DSM)"),
    "dtm": ("Terrain model", "Ground filter and digital terrain model (DTM)"),
    "contours": ("Contour lines", "Contours from the terrain model (GeoPackage, DXF)"),
    "ortho": ("Orthomosaic", "True orthophoto from the photos and the DSM"),
    "mesh": ("3D mesh", "Textured surface mesh"),
    "classify": ("Point classes", "Ground, vegetation, buildings"),
    "reflectance": ("Reflectance", "Multispectral reflectance and indices"),
    "thermal": ("Temperature", "Radiometric temperature map"),
    "splat": ("Gaussian splats", "Photorealistic 3D model"),
    "report": ("Report", "Quality report"),
    "clouds": ("Cloud files", "COPC and LAZ copies of the point clouds"),
    "tiles3d": ("Web 3D files", "glTF model and 3D Tiles of the mesh and the point cloud"),
    "orient": ("Whole block", "Alignment, georeferencing and adjustment of all photos on every control point"),
    "split": ("Split into parts", "The block needs more memory than allowed: cut it into overlapping parts"),
    "submodels": ("Process the parts", "Every part to its products, one after another"),
    "merge": ("Merge", "One DSM, DTM, orthomosaic and point cloud from all parts"),
}
STATE_TEXT = {"pending": "Waiting", "skipped": "Up to date", "running": "Running", "done": "Done", "failed": "Failed",
              "cancelled": "Stopped", "disabled": "Off", "cached": "Done earlier"}


def stage_title(name: str) -> tuple[str, str]:
    t, d = STAGE_TITLES.get(name, (name.replace("_", " ").capitalize(), ""))
    return tr(t), tr(d)


class StageRow(QFrame):
    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.state = "pending"
        self.fraction = 0.0
        self.started = None
        self.seconds = None
        self.setProperty("card", "true")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(12)
        self.mark = QLabel()
        self.mark.setFixedSize(22, 22)
        self.spin = Spinner(20)
        self.spin.hide()
        lay.addWidget(self.mark)
        lay.addWidget(self.spin)
        mid = QVBoxLayout()
        mid.setSpacing(3)
        title, desc = stage_title(name)
        top = QHBoxLayout()
        self.title = label(title, "h2")
        top.addWidget(self.title)
        self.chip = Chip("")
        top.addWidget(self.chip)
        top.addStretch(1)
        mid.addLayout(top)
        self.desc = label(desc, "muted")
        self.desc.setMinimumWidth(10)
        mid.addWidget(self.desc)
        self.bar = QProgressBar()
        self.bar.setProperty("thin", "true")
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        mid.addWidget(self.bar)
        lay.addLayout(mid, 1)
        self.time = label("", "muted")
        self.time.setMinimumWidth(110)
        self.time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.time)
        self.default_desc = desc
        self.set_state("pending", 0.0)

    def set_state(self, state: str, fraction: float | None = None, seconds: float | None = None,
                  message: str | None = None):
        c = theme.colors()
        if state == "running" and self.state != "running":
            self.started = time.monotonic()
        self.state = state
        if fraction is not None:
            self.fraction = max(0.0, min(1.0, fraction))
            self.bar.setValue(int(1000 * self.fraction))
        if seconds is not None:
            self.seconds = seconds
        running = state == "running"
        self.spin.setVisible(running)
        self.mark.setVisible(not running)
        if running:
            self.spin.start()
        else:
            self.spin.stop()
        name, col = {"done": ("check", c.ok), "cached": ("check", c.muted), "skipped": ("check", c.muted),
                     "failed": ("x", c.danger), "cancelled": ("alert", c.warn), "disabled": ("skip", c.border),
                     }.get(state, ("circle", c.border))
        self.mark.setPixmap(icons.pixmap(name, col, 20))
        kind = {"done": "chip", "running": "chip", "failed": "chip-error", "cancelled": "chip-warn"}.get(
            state, "chip-muted")
        self.chip.set(tr(STATE_TEXT.get(state, state)), kind)
        self.bar.setVisible(state in ("running", "done", "failed", "cancelled"))
        self.bar.setProperty("state", state)
        theme.repolish(self.bar)
        self.setEnabled(state != "disabled")
        if message is not None:
            self.desc.setText(message or self.default_desc)
        elif state != "running":
            self.desc.setText(self.default_desc)
        self._update_time()

    def remaining(self) -> float | None:
        if self.state != "running" or self.started is None or self.fraction < 0.03:
            return None
        el = time.monotonic() - self.started
        return el * (1 - self.fraction) / self.fraction

    def _update_time(self):
        if self.state == "running" and self.started is not None:
            el = time.monotonic() - self.started
            rem = self.remaining()
            txt = duration(el)
            if rem is not None and el > 5:
                txt += "\n" + tr("about {t} left", t=duration(rem))
            self.time.setText(txt)
        elif self.seconds is not None and self.state in ("done", "cached", "skipped"):
            self.time.setText(duration(self.seconds))
        elif self.state == "disabled":
            self.time.setText("")
        else:
            self.time.setText("")

    def tick(self):
        if self.state == "running":
            self._update_time()


class ProcessPage(QWidget):
    """Stage timeline, overall progress and the log."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.rows: dict[str, StageRow] = {}
        self.run_started: float | None = None
        self.n_images = 0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 22)
        outer.setSpacing(14)
        # overall card
        top = Card()
        head = QHBoxLayout()
        col = QVBoxLayout()
        self.headline = label(tr("Ready to process"), "title")
        col.addWidget(self.headline)
        self.step_label = label("", "muted")
        col.addWidget(self.step_label)
        head.addLayout(col, 1)
        self.run_btn = button(tr("Start processing"), "primary", "play")
        self.rerun_btn = button(tr("Process all again"), "flat", "refresh")
        self.stop_btn = button(tr("Stop"), "danger", "stop")
        self.stop_btn.hide()
        head.addWidget(self.rerun_btn)
        head.addWidget(self.run_btn)
        head.addWidget(self.stop_btn)
        top.add(head)
        self.overall = QProgressBar()
        self.overall.setRange(0, 1000)
        self.overall.setTextVisible(False)
        top.add(self.overall)
        info = QHBoxLayout()
        self.elapsed = label("", "muted")
        self.eta = label("", "muted")
        info.addWidget(self.elapsed)
        info.addStretch(1)
        info.addWidget(self.eta)
        top.add(info)
        outer.addWidget(top)
        split = QSplitter(Qt.Vertical)
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        inner = QWidget()
        self.list_lay = QVBoxLayout(inner)
        self.list_lay.setContentsMargins(0, 0, 6, 0)
        self.list_lay.setSpacing(8)
        self.list_lay.addStretch(1)
        self.scroll.setWidget(inner)
        split.addWidget(self.scroll)
        logbox = QWidget()
        ll = QVBoxLayout(logbox)
        ll.setContentsMargins(0, 0, 0, 0)
        lh = QHBoxLayout()
        lh.addWidget(label(tr("Log"), "h2"))
        lh.addStretch(1)
        self.copy_btn = button(tr("Copy"), "flat", "file", self._copy_log)
        lh.addWidget(self.copy_btn)
        ll.addLayout(lh)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFont(theme.mono_font(9))
        ll.addWidget(self.log_view)
        split.addWidget(logbox)
        split.setSizes([520, 180])
        outer.addWidget(split, 1)

    # -- rows -------------------------------------------------------------------
    def set_stages(self, status: list[dict]):
        for r in self.rows.values():
            r.setParent(None)
            r.deleteLater()
        self.rows = {}
        for st in status:
            row = StageRow(st["stage"])
            self.list_lay.insertWidget(self.list_lay.count() - 1, row)
            self.rows[st["stage"]] = row
            if not st["enabled"]:
                row.set_state("disabled", 0.0)
            elif st["done"]:
                row.set_state("cached", 1.0, st.get("seconds"))
        self.update_overall()
        active = [r for r in self.rows.values() if r.state != "disabled"]
        if active and all(r.state == "cached" for r in active):
            self.headline.setText(tr("Everything is up to date"))
            self.step_label.setText(tr("Change a setting to process again, or process everything from the start."))
            self.run_btn.hide()
        else:
            self.headline.setText(tr("Ready to process") if not any(r.state == "cached" for r in active)
                                  else tr("Some steps need processing"))
            self.step_label.setText("")
            self.run_btn.setVisible(self.stop_btn.isHidden())

    def set_stage(self, name, state, fraction, seconds=None, message=None):
        r = self.rows.get(name)
        if r is None:
            return
        r.set_state(state, fraction, seconds, message)
        if state == "running":
            self.scroll.ensureWidgetVisible(r, 0, 60)
        if state == "done" and seconds and self.n_images:
            QSettings("Topolux", "topolux").setValue(f"timing/{name}", seconds / self.n_images)

    def stage_state(self, name) -> str | None:
        r = self.rows.get(name)
        return None if r is None else r.state

    def update_overall(self):
        active = [r for r in self.rows.values() if r.state != "disabled"]
        if not active:
            self.overall.setValue(0)
            return
        self.overall.setValue(int(1000 * sum(r.fraction for r in active) / len(active)))

    def estimate_left(self) -> float | None:
        """Seconds left: the running stage's own estimate plus earlier timings of the stages still waiting."""
        s = QSettings("Topolux", "topolux")
        total, known = 0.0, False
        for r in self.rows.values():
            if r.state == "running":
                rem = r.remaining()
                if rem is None:
                    return None
                total += rem
                known = True
            elif r.state == "pending" and self.n_images:
                per = s.value(f"timing/{r.name}")
                if per is not None:
                    total += float(per) * self.n_images
        return total if known else None

    def tick(self):
        for r in self.rows.values():
            r.tick()
        if self.run_started is not None:
            self.elapsed.setText(tr("Elapsed {t}", t=duration(time.monotonic() - self.run_started)))
            rem = self.estimate_left()
            self.eta.setText(tr("About {t} left", t=duration(rem)) if rem else "")

    def set_running(self, running: bool):
        self.run_btn.setVisible(not running)
        self.rerun_btn.setVisible(not running)
        self.stop_btn.setVisible(running)
        if running:
            self.run_started = time.monotonic()
            self.eta.setText("")
        else:
            self.run_started = None

    def log(self, text: str):
        self.log_view.appendPlainText(text)

    def _copy_log(self):
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.log_view.toPlainText())
