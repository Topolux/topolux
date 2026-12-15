"""Project page card: the photo check (blur, exposure, copies, GPS, overlap) with a
choice to leave photos out.

The check runs in the background when a project opens and again when the
photos or the check settings change. Pixel statistics are cached in the
project's work folder, so running it again after a photo is left out takes
a moment only.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from topolux.check import MESSAGES, NOTES
from topolux.gui.i18n import number, tr
from topolux.gui.widgets import Card, Chip, button, label

_pool = ThreadPoolExecutor(1, thread_name_prefix="topolux-check")
COLUMNS = ("Leave out", "Photo", "Warning")
MAP_SIZE = 240


def issue_text(issue) -> str:
    """The issue's sentence in the current language."""
    template = MESSAGES.get(issue.kind) or NOTES.get(issue.kind) or issue.kind
    try:
        return tr(template, **issue.values)
    except (KeyError, IndexError, ValueError):
        return issue.text()


def coverage_pixmap(result, size: int = MAP_SIZE) -> QPixmap | None:
    rgba = result.coverage_rgba(max_size=600) if result is not None else None
    if rgba is None:
        return None
    h, w = rgba.shape[:2]
    img = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(img).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class CheckCard(Card):
    """Shows the photo check of a project; ``exclude_changed(list)`` carries the photos to leave out."""

    exclude_changed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(tr("Photo check"),
                         tr("Finds blurred, badly exposed and repeated photos and estimates the overlap before "
                            "processing. Nothing is left out unless you tick it."), parent=parent)
        self.cfg = None
        self.result = None
        self._key = None
        self._job: Future | None = None
        self._progress = 0.0
        self.chip = Chip("")
        self.chip.hide()
        self.header.addWidget(self.chip)
        top = QHBoxLayout()
        top.setSpacing(16)
        col = QVBoxLayout()
        col.setSpacing(6)
        self.status = label("", "muted", wrap=True)
        col.addWidget(self.status)
        self.summary = label("", None, wrap=True)
        col.addWidget(self.summary)
        self.notes = label("", "warn", wrap=True)
        self.notes.hide()
        col.addWidget(self.notes)
        col.addStretch(1)
        acts = QHBoxLayout()
        self.all_btn = button(tr("Leave out all photos with warnings"), "flat", None, self.exclude_all)
        acts.addWidget(self.all_btn)
        self.again_btn = button(tr("Check again"), "flat", None, lambda: self.request(self.cfg, force=True))
        acts.addWidget(self.again_btn)
        acts.addStretch(1)
        col.addLayout(acts)
        top.addLayout(col, 1)
        mcol = QVBoxLayout()
        self.map = QLabel()
        self.map.setAlignment(Qt.AlignCenter)
        self.map.setToolTip(tr("Photos over each spot, estimated from the GPS positions: red 1, orange 2, "
                               "yellow 3 or 4, green 5 or more; gaps in magenta."))
        mcol.addWidget(self.map)
        self.map_caption = label(tr("Coverage: red 1 photo, green 5 or more"), "muted")
        self.map_caption.setAlignment(Qt.AlignCenter)
        mcol.addWidget(self.map_caption)
        top.addLayout(mcol)
        self.add(top)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([tr(c) for c in COLUMNS])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.hide()
        self.add(self.table)
        self.boxes: dict[str, QCheckBox] = {}
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._poll)
        self._show_map(None)
        self.all_btn.hide()

    # -- running ------------------------------------------------------------------------------------------
    @staticmethod
    def key(cfg) -> tuple:
        return (str(cfg.image_dir), cfg.project.recursive, tuple(sorted(cfg.project.exclude)), cfg.project.mode,
                tuple(sorted(cfg.check.model_dump().items())), tuple(map(str, cfg.project.extra_images)),
                cfg.project.skip_copies)

    def request(self, cfg, force: bool = False) -> None:
        """Check the photos of ``cfg`` unless the same check already ran or runs."""
        if cfg is None:
            return
        self.cfg = cfg
        key = self.key(cfg)
        if not force and key == self._key:
            return
        self._key = key
        if self._job is not None and not self._job.done():
            self._job.cancel()
        self._progress = 0.0
        threads = cfg.compute.threads or 0
        self._job = _pool.submit(self._run, cfg, threads)
        self.status.setText(tr("Checking the photos…"))
        self.again_btn.setEnabled(False)
        self.timer.start()

    def _run(self, cfg, threads):
        from topolux.check import check_project

        def progress(f, _msg):
            self._progress = f

        return check_project(cfg, progress=progress, threads=threads)

    def _poll(self):
        job = self._job
        if job is None:
            self.timer.stop()
            return
        if not job.done():
            self.status.setText(tr("Checking the photos… {pct} %", pct=int(100 * self._progress)))
            return
        self.timer.stop()
        self._job = None
        self.again_btn.setEnabled(True)
        try:
            result = job.result()
        except Exception as exc:  # noqa: BLE001 - shown to the user; processing is not affected
            self.result = None
            self.status.setText(tr("The photo check failed: {err}", err=str(exc) or type(exc).__name__))
            return
        self.show_result(result)

    def wait(self, timeout: float = 60.0) -> bool:
        """Block until a running check ends (tests and scripts)."""
        if self._job is not None:
            self._job.result(timeout)
            self._poll()
        return self.result is not None

    # -- showing ------------------------------------------------------------------------------------------
    def show_result(self, result) -> None:
        self.result = result
        s = result.summary
        n = s.get("photos", len(result.photos))
        flagged = [p for p in result.photos if p.flagged]
        listed = [p for p in result.photos if p.flagged or p.excluded]
        if not n:
            self.status.setText(tr("No photos to check."))
        elif flagged:
            self.status.setText(tr("{n} of {total} photos have a warning.", n=len(flagged), total=n))
        else:
            self.status.setText(tr("All {total} photos look fine.", total=n))
        self.chip.setVisible(bool(n))
        if flagged:
            self.chip.set(tr("{n} warnings", n=len(flagged)) if len(flagged) > 1 else tr("1 warning"), "chip-warn")
        else:
            self.chip.set(tr("No warnings"), "chip")
        parts = []
        if s.get("gsd_m"):
            parts.append(tr("Ground pixel {gsd} cm at {h} m", gsd=number(100 * s["gsd_m"], 2),
                            h=number(s.get("flight_height_m") or 0, 0)))
        if s.get("forward_overlap") is not None:
            side = s.get("side_overlap")
            parts.append(tr("overlap {f} % forward, {s} % side", f=round(100 * s["forward_overlap"]),
                            s=round(100 * side) if side is not None else "–"))
        if s.get("excluded"):
            parts.append(tr("{n} left out", n=s["excluded"]))
        self.summary.setText("  ·  ".join(parts))
        self.summary.setVisible(bool(parts))
        notes = [issue_text(i) for i in result.notes]
        self.notes.setText("\n".join("• " + t for t in notes))
        self.notes.setVisible(bool(notes))
        self._show_map(result)
        self._fill(listed)
        self.all_btn.setVisible(any(not p.excluded for p in flagged))

    def _show_map(self, result):
        pm = coverage_pixmap(result)
        self.map.setVisible(pm is not None)
        self.map_caption.setVisible(pm is not None)
        if pm is not None:
            self.map.setPixmap(pm)

    def _fill(self, listed) -> None:
        t = self.table
        t.setRowCount(len(listed))
        self.boxes = {}
        for r, p in enumerate(listed):
            box = QCheckBox()
            box.setChecked(p.excluded)
            box.toggled.connect(self._box_toggled)
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(8, 0, 8, 0)
            hl.addWidget(box)
            hl.setAlignment(Qt.AlignCenter)
            t.setCellWidget(r, 0, holder)
            self.boxes[p.name] = box
            t.setItem(r, 1, QTableWidgetItem(p.name))
            texts = [issue_text(i) for i in p.issues if i.severity == "warning"] or [tr("Left out")]
            t.setItem(r, 2, QTableWidgetItem("; ".join(texts)))
        t.setVisible(bool(listed))
        t.resizeRowsToContents()
        t.setFixedHeight(min(300, t.horizontalHeader().sizeHint().height() + t.verticalHeader().length() + 14))

    # -- leaving out --------------------------------------------------------------------------------------
    def excluded(self) -> list[str]:
        """Photos left out: the ticked rows and those left out that are not listed."""
        keep = set(self.cfg.project.exclude) if self.cfg is not None else set()
        keep -= set(self.boxes)
        return sorted(keep | {n for n, b in self.boxes.items() if b.isChecked()})

    def _box_toggled(self, _on):
        self.exclude_changed.emit(self.excluded())

    def exclude_all(self):
        if self.result is None:
            return
        for p in self.result.photos:
            if p.flagged and p.name in self.boxes:
                self.boxes[p.name].blockSignals(True)
                self.boxes[p.name].setChecked(True)
                self.boxes[p.name].blockSignals(False)
        self.exclude_changed.emit(self.excluded())
