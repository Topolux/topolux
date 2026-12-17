"""New project wizard: scenario, photos or videos, location, kind of project, quality and outputs, where to save."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import topolux
from topolux import scenarios as SC
from topolux.core.config import Config
from topolux.gui import fields as F
from topolux.gui import icons, presets, scan, theme
from topolux.gui.crs import CrsPicker
from topolux.gui.crs import describe as crs_describe
from topolux.gui.i18n import duration, number, tr
from topolux.gui.project_page import PathRow, crs_items
from topolux.gui.widgets import Card, ChoiceButton, ClickFrame, Switch, button, label

STEPS = ("Scenario", "Photos", "Location", "Processing", "Save")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".mts", ".m2ts", ".webm", ".insv")
VIDEO_FILTER = "Videos (*.mp4 *.mov *.m4v *.3gp *.avi *.mkv *.mts *.m2ts *.webm *.insv);;All files (*)"


def create_project(folder: Path, images: Path | None, name: str, crs: str | None = None,
                   control: Path | None = None, observations: Path | None = None, preset: str | None = None,
                   outputs: dict[str, bool] | None = None, overwrite: bool = False,
                   control_crs: str | None = None, mode: str = "aerial", videos: list[Path] | None = None,
                   scenario: SC.Scenario | None = None, control_columns: list[str] | None = None) -> Path:
    """Write ``topolux.toml`` in ``folder`` with the wizard's choices; returns its path.

    ``scenario``: set the project up for that kind of work first; ``mode``, ``preset`` and
    ``outputs`` then change only what differs from it. ``preset``: quality, ``balanced`` (or the
    scenario's) when not given.

    ``control_columns``: the field of each column of the control points file, when its header has
    no names Topolux knows (``[control] columns``).

    ``videos``: video files picked one by one. Their key frames go to ``images``
    (``<folder>/images`` when no photo folder is given).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if images is None:
        images = folder / "images"
        images.mkdir(parents=True, exist_ok=True)
    toml = folder / "topolux.toml"
    if toml.exists():
        if not overwrite:
            raise FileExistsError(toml)
        toml.unlink()

    def rel(p):
        return None if p is None else F.relative_path(Path(p), folder).as_posix()

    proj = topolux.Project.create(folder, images=rel(images), name=name, crs=crs, control=rel(control),
                                  observations=rel(observations))
    cfg = proj.config
    if scenario is not None:
        cfg = SC.apply(cfg, scenario)
        if mode != cfg.project.mode:
            cfg = presets.with_mode(cfg, mode)
        if preset and preset != (scenario.quality or presets.current_preset(cfg)):
            cfg = presets.apply_preset(cfg, preset)
    else:
        cfg = presets.apply_preset(cfg, preset or "balanced")
        if mode != cfg.project.mode:
            cfg = presets.with_mode(cfg, mode)
    if videos:
        cfg = F.with_value(cfg, "video.files", [rel(v) for v in videos])
    if control is not None and control_crs and control_crs != crs:
        cfg = F.with_value(cfg, "control.crs", control_crs)
    if control is not None and control_columns:
        cfg = F.with_value(cfg, "control.columns", list(control_columns))
    for sec, on in (outputs or {}).items():
        cfg = presets.set_output(cfg, sec, on)
    proj.config = cfg
    proj.save()
    return proj.path


class DropZone(ClickFrame):
    dropped = Signal(str)  # a folder
    videos_dropped = Signal(list)  # video files

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("card", "drop")
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(170)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        ic = QLabel()
        ic.setPixmap(icons.pixmap("folder-plus", theme.colors().accent, 40))
        ic.setAlignment(Qt.AlignCenter)
        lay.addWidget(ic)
        t = label(tr("Drop the photo folder or videos here"), "h2")
        t.setAlignment(Qt.AlignCenter)
        lay.addWidget(t)
        d = label(tr("or click to choose the folder. Phone photos (HEIC, RAW) and videos (MP4, MOV) work as "
                     "they are."), "muted", wrap=True)
        d.setAlignment(Qt.AlignCenter)
        lay.addWidget(d)

    def _hover(self, on):
        self.setProperty("hover", "true" if on else "false")
        theme.repolish(self)

    def dragEnterEvent(self, ev):  # noqa: N802
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
            self._hover(True)

    def dragLeaveEvent(self, ev):  # noqa: N802
        self._hover(False)

    def dropEvent(self, ev):  # noqa: N802
        self._hover(False)
        paths = [Path(u.toLocalFile()) for u in ev.mimeData().urls()]
        vids = [p for p in paths if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        if vids:
            self.videos_dropped.emit(vids)
            return
        for u in ev.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_file():
                p = p.parent
            if p.is_dir():
                self.dropped.emit(str(p))
                return


class StepBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.items = []
        for i, s in enumerate(STEPS):
            n = label(str(i + 1), "chip-muted")
            t = label(tr(s), "muted")
            lay.addWidget(n)
            lay.addWidget(t)
            if i < len(STEPS) - 1:
                line = QWidget()
                line.setFixedHeight(1)
                line.setMinimumWidth(24)
                line.setStyleSheet(f"background: {theme.colors().border};")
                lay.addWidget(line, 1)
            self.items.append((n, t))

    def set_step(self, k):
        for i, (n, t) in enumerate(self.items):
            n.setProperty("role", "chip" if i <= k else "chip-muted")
            t.setProperty("role", "h2" if i == k else "muted")
            theme.repolish(n)
            theme.repolish(t)


class NewProjectWizard(QDialog):
    """``exec()`` then read ``project_path`` (and ``start_now``)."""

    def __init__(self, parent=None, images: str | Path | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("New project"))
        self.setMinimumSize(820, 600)
        self.project_path: Path | None = None
        self.start_now = True
        self.survey: scan.SurveyScan | None = None
        self.control_crs: str | None = None
        self.images: Path | None = None
        self.video_files: list[Path] | None = None  # videos picked one by one, not a folder
        self.mode = "aerial"
        self.scenario: SC.Scenario | None = None
        self._pool = ThreadPoolExecutor(1)
        self._future = None
        self._progress = (0, 0)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 20)
        lay.setSpacing(16)
        lay.addWidget(label(tr("New project"), "title"))
        self.bar = StepBar()
        lay.addWidget(self.bar)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._page_scenario())
        self.pages.addWidget(self._page_photos())
        self.pages.addWidget(self._page_location())
        self.pages.addWidget(self._page_processing())
        self.pages.addWidget(self._page_save())
        lay.addWidget(self.pages, 1)
        nav = QHBoxLayout()
        self.cancel_btn = button(tr("Cancel"), "flat", None, self.reject)
        nav.addWidget(self.cancel_btn)
        nav.addStretch(1)
        self.back_btn = button(tr("Back"), None, "back", self._back)
        self.next_btn = button(tr("Next"), "primary", "next", self._next)
        nav.addWidget(self.back_btn)
        nav.addWidget(self.next_btn)
        lay.addLayout(nav)
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._poll)
        self._go(0)
        if images:
            self.choose_images(str(images))

    # -- pages ------------------------------------------------------------------
    def _page_scenario(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label(tr("What is the project for?"), "h2"), 1)
        head.addWidget(button(tr("Open a scenario file…"), "flat", "folder", self._open_scenario_file))
        lay.addLayout(head)
        lay.addWidget(label(tr("A scenario sets which steps run and with which settings. Everything can still be "
                               "changed later."), "muted", wrap=True))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        inner = QWidget()
        self.sc_grid = QGridLayout(inner)
        self.sc_grid.setContentsMargins(0, 0, 4, 0)
        self.sc_grid.setSpacing(8)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        self.sc_group = QButtonGroup(self)
        self.sc_buttons: dict[str, ChoiceButton] = {}
        self.sc_detail = label("", "muted", wrap=True)
        lay.addWidget(self.sc_detail)
        self._fill_scenarios()
        return w

    def _fill_scenarios(self):
        for b in self.sc_buttons.values():
            self.sc_group.removeButton(b)
            b.deleteLater()
        self.sc_buttons = {}
        items = [("", tr("Automatic"), tr("Topolux picks the kind of project from the photos. Good when the work "
                                         "fits none of the others."))]
        for sc in SC.all_scenarios():
            items.append((sc.key, tr(sc.title) if sc.builtin else sc.title, tr(sc.summary) if sc.builtin
                          else (sc.summary or tr("Your scenario"))))
        for i, (key, title, summary) in enumerate(items):
            b = ChoiceButton(title, summary)
            b.clicked.connect(lambda _=False, k=key: self.choose_scenario(k))
            self.sc_group.addButton(b)
            self.sc_buttons[key] = b
            self.sc_grid.addWidget(b, i // 3, i % 3)
        cur = self.scenario.key if self.scenario else ""
        self.sc_buttons.get(cur, self.sc_buttons[""]).setChecked(True)

    def _open_scenario_file(self):
        f, _ = QFileDialog.getOpenFileName(self, tr("Open a scenario file…"), str(Path.home()),
                                           tr("Scenarios (*.toml);;All files (*)"))
        if not f:
            return
        try:
            sc = SC.import_file(f, overwrite=True)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Topolux", tr("Could not read the scenario:\n{e}", e=exc))
            return
        self.scenario = sc
        self._fill_scenarios()
        self.choose_scenario(sc.key)

    def choose_scenario(self, key: str | SC.Scenario | None):
        """Set the wizard up for a scenario (a key, a scenario, or ``""``/None for automatic)."""
        sc = key if isinstance(key, SC.Scenario) else (SC.find(key) if key else None)
        self.scenario = sc
        b = self.sc_buttons.get(sc.key if sc else "")
        if b is not None:
            b.setChecked(True)
        if sc is None:
            self.sc_detail.clear()
            self.set_mode(scan.suggest_mode(self.survey) if self.survey is not None else "aerial")
            for k, qb in self.q_buttons.items():
                qb.setChecked(k == "balanced")
            self._mode_note()
            return
        cfg = SC.apply(Config(), sc)
        self.set_mode(sc.mode)
        q = presets.current_preset(cfg)
        for k, qb in self.q_buttons.items():
            qb.setChecked(k == q)
        for sec, on in presets.outputs_enabled(cfg).items():
            if sec in self.switches:
                self.switches[sec].setChecked(on)
        lines = [("• " + (tr(h) if sc.builtin else h)) for h in sc.hints]
        if sc.needs:
            lines.insert(0, tr("For {k} cameras only.", k=tr(sc.needs)))
        self.sc_detail.setText("\n".join(lines))
        self._mode_note()

    def _mode_note(self):
        """Say so when the photos look like another kind of project than the scenario's."""
        s, sc = self.survey, self.scenario
        if s is None or sc is None:
            self.m_note.hide()
            return
        guess = scan.suggest_mode(s)
        if guess == sc.mode:
            self.m_note.hide()
            return
        title = dict((k, t) for k, t, _ in presets.MODES)[guess]
        self.m_note.setText(tr("The photos look like a {m} project; the scenario sets its own kind. Change it here "
                               "if the photos are right.", m=tr(title)))
        self.m_note.show()

    def _page_photos(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.drop = DropZone()
        self.drop.clicked.connect(self._browse_images)
        self.drop.dropped.connect(self.choose_images)
        self.drop.videos_dropped.connect(self.choose_videos)
        lay.addWidget(self.drop)
        vrow = QHBoxLayout()
        vrow.addStretch(1)
        self.video_btn = button(tr("Choose video files…"), "flat", "image", self._browse_videos)
        vrow.addWidget(self.video_btn)
        lay.addLayout(vrow)
        self.scan_card = Card()
        head = QHBoxLayout()
        self.folder_label = label("", "h2")
        head.addWidget(self.folder_label, 1)
        head.addWidget(button(tr("Change"), "flat", "folder", self._browse_images))
        head.addWidget(button(tr("Videos…"), "flat", "image", self._browse_videos))
        self.scan_card.add(head)
        self.scan_bar = QProgressBar()
        self.scan_bar.setRange(0, 1000)
        self.scan_card.add(self.scan_bar)
        self.facts = QGridLayout()
        self.facts.setHorizontalSpacing(28)
        self.facts.setVerticalSpacing(6)
        self.fact_labels = {}
        for i, (k, t) in enumerate((("photos", "Photos"), ("camera", "Camera"), ("gps", "GPS positions"),
                                    ("area", "Area"), ("height", "Height"), ("control", "Control points"),
                                    ("videos", "Videos"))):
            self.facts.addWidget(label(tr(t), "muted"), i // 2, (i % 2) * 2)
            v = label("–")
            self.facts.addWidget(v, i // 2, (i % 2) * 2 + 1)
            self.fact_labels[k] = v
        self.facts.setColumnStretch(1, 1)
        self.facts.setColumnStretch(3, 1)
        self.scan_card.add(self.facts)
        self.scan_warn = label("", "warn", wrap=True)
        self.scan_card.add(self.scan_warn)
        self.scan_card.hide()
        lay.addWidget(self.scan_card)
        lay.addStretch(1)
        return w

    def _page_location(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        c = Card(tr("Coordinate system of the results"),
                 tr("Maps, surface models and point clouds come out in this system. Topolux suggests one from "
                    "the photo positions; More coordinate systems lists every EPSG system."))
        self.crs = CrsPicker(title=tr("Coordinate system of the results"))
        c.add(self.crs)
        self.crs_note = label("", "muted", wrap=True)
        c.add(self.crs_note)
        lay.addWidget(c)
        g = Card(tr("Ground control points (optional)"),
                 tr("Surveyed points that are visible in the photos. They tie the results to the ground with "
                    "centimetre accuracy. You can also add them later."))
        form = QGridLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.addWidget(label(tr("Control points file")), 0, 0)
        self.gcp = PathRow(tr("CSV or TXT: name, X, Y, Z"), tr("Point files (*.csv *.txt);;All files (*)"))
        self.gcp.edited.connect(self._gcp_changed)
        form.addWidget(self.gcp, 0, 1)
        self.gcp_crs_label = label(tr("System of the control points"))
        form.addWidget(self.gcp_crs_label, 1, 0)
        self.gcp_crs = CrsPicker(none_text=tr("Same as the output system"), title=tr("System of the control points"))
        self.gcp_crs.picked.connect(self._gcp_crs_picked)
        form.addWidget(self.gcp_crs, 1, 1)
        form.addWidget(label(tr("Marks on the photos")), 2, 0)
        self.obs = PathRow(tr("CSV: point, photo, column, row"), tr("Point files (*.csv *.txt);;All files (*)"))
        form.addWidget(self.obs, 2, 1)
        form.setColumnStretch(1, 1)
        g.add(form)
        self.gcp_found = label("", "ok", wrap=True)
        g.add(self.gcp_found)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    def _page_processing(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        m = Card(tr("Kind of project"), tr("Topolux suggests one from the photos; you can change it later."))
        mrow = QHBoxLayout()
        self.m_group = QButtonGroup(self)
        self.m_buttons = {}
        for key, title, summary in presets.MODES:
            b = ChoiceButton(tr(title), tr(summary))
            b.clicked.connect(lambda _=False, k=key: self.set_mode(k))
            self.m_group.addButton(b)
            self.m_buttons[key] = b
            mrow.addWidget(b)
        self.m_buttons["aerial"].setChecked(True)
        m.add(mrow)
        self.m_note = label("", "warn", wrap=True)
        self.m_note.hide()
        m.add(self.m_note)
        lay.addWidget(m)
        q = Card(tr("Quality"), tr("You can change this later on the project page."))
        row = QHBoxLayout()
        self.q_group = QButtonGroup(self)
        self.q_buttons = {}
        for key in presets.PRESET_ORDER:
            p = presets.PRESETS[key]
            b = ChoiceButton(tr(p.title), tr(p.summary))
            self.q_group.addButton(b)
            self.q_buttons[key] = b
            row.addWidget(b)
        self.q_buttons["balanced"].setChecked(True)
        q.add(row)
        self.q_hint = label("", "muted", wrap=True)
        q.add(self.q_hint)
        lay.addWidget(q)
        o = Card(tr("Outputs"))
        og = QGridLayout()
        og.setHorizontalSpacing(24)
        og.setVerticalSpacing(10)
        self.switches = {}
        for i, (sec, title) in enumerate(presets.OUTPUTS):
            s = Switch(tr(title))
            s.setChecked(sec not in ("classify",))
            self.switches[sec] = s
            og.addWidget(s, i // 3, i % 3)
        o.add(og)
        lay.addWidget(o)
        lay.addStretch(1)
        return w

    def _page_save(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        c = Card(tr("Project"))
        form = QGridLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.addWidget(label(tr("Name")), 0, 0)
        self.name = QLineEdit()
        form.addWidget(self.name, 0, 1)
        form.addWidget(label(tr("Project folder")), 1, 0)
        frow = QHBoxLayout()
        self.folder = QLineEdit()
        frow.addWidget(self.folder, 1)
        frow.addWidget(button(tr("Browse…"), "flat", "folder", self._browse_folder))
        form.addLayout(frow, 1, 1)
        form.setColumnStretch(1, 1)
        c.add(form)
        c.add(label(tr("Topolux writes topolux.toml and a topolux_out folder for the results here. "
                       "The photos stay where they are."), "muted", wrap=True))
        lay.addWidget(c)
        self.summary = Card(tr("Summary"))
        self.summary_text = label("", None, wrap=True)
        self.summary.add(self.summary_text)
        lay.addWidget(self.summary)
        self.start_box = QCheckBox(tr("Start processing right away"))
        self.start_box.setChecked(True)
        lay.addWidget(self.start_box)
        lay.addStretch(1)
        return w

    # -- photos -----------------------------------------------------------------
    def _browse_images(self):
        d = QFileDialog.getExistingDirectory(self, tr("Photo folder"), str(self.images or Path.home()))
        if d:
            self.choose_images(d)

    def _browse_videos(self):
        start = str(self.images or Path.home())
        files, _ = QFileDialog.getOpenFileNames(self, tr("Videos"), start, tr(VIDEO_FILTER))
        if files:
            self.choose_videos([Path(f) for f in files])

    def choose_videos(self, files):
        """Videos picked one by one; their key frames become the photos of a close-range project."""
        files = [Path(f) for f in files]
        self._start_scan(files[0].parent, files)

    def choose_images(self, folder: str):
        self._start_scan(Path(folder), None)

    def set_mode(self, mode: str):
        """Kind of project; switches the outputs to that kind's defaults."""
        self.mode = mode
        for k, b in self.m_buttons.items():
            b.setChecked(k == mode)
        close = mode == "closerange"
        for sec, sw in self.switches.items():
            sw.setChecked(sec not in (("dsm", "dtm", "ortho", "classify") if close else ("classify",)))

    def _start_scan(self, folder: Path, videos: list[Path] | None):
        self.images = folder
        self.video_files = videos
        self.survey = None
        self.drop.hide()
        self.video_btn.hide()
        self.scan_card.show()
        self.folder_label.setText(", ".join(v.name for v in videos) if videos else str(self.images))
        self.scan_bar.show()
        self.scan_bar.setValue(0)
        for v in self.fact_labels.values():
            v.setText("…")
        self.scan_warn.clear()
        self._progress = (0, 0)

        def progress(done, total):
            self._progress = (done, total)

        self._future = self._pool.submit(scan.scan_folder, self.images, progress, 8, False, videos)
        self.timer.start()
        self._update_buttons()

    def _poll(self):
        done, total = self._progress
        if total:
            self.scan_bar.setValue(int(1000 * done / total))
            self.fact_labels["photos"].setText(tr("reading {d} of {n}", d=done, n=total))
        if self._future is None or not self._future.done():
            return
        self.timer.stop()
        try:
            self.survey = self._future.result()
        except Exception as exc:  # noqa: BLE001
            self.survey = scan.SurveyScan(self.images)
            self.survey.warnings.append(("Could not read the folder: {e}", {"e": exc}))
        self._future = None
        self._show_survey()
        self._update_buttons()

    def wait_scan(self, timeout: float = 60.0):
        if self._future is not None:
            self._future.result(timeout)
            self._poll()

    def _show_survey(self):
        s = self.survey
        self.scan_bar.hide()
        f = self.fact_labels
        f["photos"].setText(number(s.count) + (f"  ·  {s.megapixels:.0f} MP" if s.megapixels else ""))
        f["camera"].setText(tr(s.camera) if s.camera else "–")
        if s.count:
            gps = f"{s.with_gps} / {s.count}"
            if s.rtk_fixed:
                gps += "  ·  " + tr("{n} RTK fixed", n=s.rtk_fixed)
            f["gps"].setText(gps)
        else:
            f["gps"].setText("–")
        f["area"].setText(f"≈ {number(s.extent_m)} m" if s.extent_m else "–")
        f["height"].setText(f"{s.alt:.0f} m " + tr("above sea level") if s.alt is not None else "–")
        f["control"].setText(s.control.name if s.control else tr("none found"))
        if s.videos:
            v = tr("{n} videos", n=len(s.videos)) if len(s.videos) > 1 else s.videos[0].name
            f["videos"].setText(v + (f"  ·  {duration(s.video_seconds)}" if s.video_seconds else ""))
        else:
            f["videos"].setText(tr("none"))
        self.scan_warn.setText("\n".join("• " + w for w in s.messages()))
        self.scan_warn.setVisible(bool(s.warnings))
        # later pages
        self.control_crs = s.control_crs
        self.gcp.set(s.control, s.folder)
        self._fill_crs()
        self.obs.set(s.observations, s.folder)
        found = [p.name for p in (s.control, s.observations) if p]
        self.gcp_found.setText(tr("Found in the folder: {f}", f=", ".join(found)) if found else "")
        self.gcp_found.setVisible(bool(found))
        if s.count > 800:
            self.q_hint.setText(tr("{n} photos: Fast is a good first run.", n=number(s.count)))
        else:
            self.q_hint.clear()
        if self.video_files:
            target = self.images / self.video_files[0].stem
            if target.exists() and not target.is_dir():
                target = self.images / f"{self.video_files[0].stem}_project"
        else:
            target = scan.default_project_dir(self.images)
        self.folder.setText(str(target))
        if self.scenario is None:
            self.set_mode(scan.suggest_mode(s))
        self._mode_note()
        self.name.setText(target.name)

    def _fill_crs(self):
        s = self.survey
        cc = self.control_crs
        items = crs_items(s.lat, s.lon, cc)
        if cc:
            items = [it for it in items if it[0] == cc] + [it for it in items if it[0] != cc]
            note = tr("Your control points are in {c}, so the results use it too.", c=scan.crs_name(cc) or cc)
        elif s.lat is not None:
            note = tr("Suggested from the photo positions.")
        else:
            note = tr("The photos have no GPS, so Topolux cannot suggest one. With control points, pick their "
                      "coordinate system.")
        self.crs.fill(items, items[0][0], s.lat, s.lon)
        self.crs_note.setText(note)
        has_gcp = bool(self.gcp.edit.text().strip())
        gitems = [(None, "")] + ([(cc, crs_describe(cc))] if cc else [])
        gitems += [(c, crs_describe(c)) for c, _ in crs_items(s.lat, s.lon) if c]
        self.gcp_crs.fill(gitems, cc, s.lat, s.lon)
        for w in (self.gcp_crs, self.gcp_crs_label):
            w.setVisible(has_gcp)

    def _gcp_crs_picked(self, code):
        self.control_crs = code

    def _gcp_changed(self, path):
        p = None if path is None else (path if Path(path).is_absolute() else self.gcp.base / path)
        self.control_crs = scan.control_crs(p, self.survey.gps) if p and self.survey else None
        if self.survey is not None:
            self._fill_crs()

    def _browse_folder(self):
        d = QFileDialog.getExistingDirectory(self, tr("Project folder"), self.folder.text() or str(Path.home()))
        if d:
            self.folder.setText(d)

    # -- navigation -------------------------------------------------------------
    def _go(self, k):
        self.pages.setCurrentIndex(k)
        self.bar.set_step(k)
        if k == len(STEPS) - 1:
            self._fill_summary()
        self._update_buttons()

    def _update_buttons(self):
        k = self.pages.currentIndex()
        self.back_btn.setEnabled(k > 0)
        last = k == len(STEPS) - 1
        self.next_btn.setText(tr("Create project") if last else tr("Next"))
        ready = self.survey is not None and (self.survey.count > 0 or bool(self.survey.videos))
        self.next_btn.setEnabled(ready or k != STEPS.index("Photos"))

    def _back(self):
        self._go(max(0, self.pages.currentIndex() - 1))

    def _next(self):
        k = self.pages.currentIndex()
        if k < len(STEPS) - 1:
            self._go(k + 1)
        else:
            self.finish()

    def preset(self) -> str:
        return next((k for k, b in self.q_buttons.items() if b.isChecked()), "balanced")

    def outputs(self) -> dict[str, bool]:
        return {k: s.isChecked() for k, s in self.switches.items()}

    def _fill_summary(self):
        s = self.survey
        outs = [tr(t) for k, t in presets.OUTPUTS if self.switches[k].isChecked()]
        mode = dict((k, t) for k, t, _ in presets.MODES)[self.mode]
        lines = [tr("Kind of project: {m}", m=tr(mode))]
        if self.scenario is not None:
            sc = self.scenario
            lines.insert(0, tr("Scenario: {s}", s=tr(sc.title) if sc.builtin else sc.title))
        if s and s.count:
            lines.append(tr("{n} photos from {f}", n=number(s.count), f=self.images))
        if s and s.videos:
            lines.append(tr("Videos: {v}", v=", ".join(v.name for v in s.videos)))
        lines += [
            tr("Coordinate system: {c}", c=self.crs.currentText()),
            tr("Control points: {c}", c=self.gcp.edit.text() or tr("none")),
            tr("Quality: {q}", q=tr(presets.PRESETS[self.preset()].title)),
            tr("Outputs: {o}", o=", ".join(outs) or tr("none")),
        ]
        self.summary_text.setText("\n".join(lines))

    def finish(self):
        folder = Path(self.folder.text().strip() or scan.default_project_dir(self.images))
        explicit = bool(self.video_files)
        name = self.name.text().strip() or folder.name

        def path_of(row: PathRow):
            t = row.edit.text().strip()
            if not t:
                return None
            p = Path(t)
            return p if p.is_absolute() else (row.base / p)

        control, columns = path_of(self.gcp), None
        if control is not None:
            columns = self._check_control(control, path_of(self.obs))
            if columns is False:
                return
        args = dict(folder=folder, images=None if explicit else self.images, name=name, crs=self.crs.value(),
                    control=control, observations=path_of(self.obs), preset=self.preset(),
                    outputs=self.outputs(), control_crs=self.control_crs, mode=self.mode,
                    videos=self.video_files if explicit else None, scenario=self.scenario,
                    control_columns=columns)
        try:
            self.project_path = create_project(**args)
        except FileExistsError as exc:
            r = QMessageBox.question(self, "Topolux", tr("{f} already has a project. Replace it with this new one?",
                                                         f=folder),
                                     QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if r != QMessageBox.Yes:
                if r == QMessageBox.No:
                    self.project_path = Path(exc.args[0])
                    self.start_now = False
                    self.accept()
                return
            self.project_path = create_project(**args, overwrite=True)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Topolux", tr("Could not create the project:\n{e}", e=exc))
            return
        self.start_now = self.start_box.isChecked()
        self.accept()

    def _check_control(self, points: Path, observations: Path | None):
        """Read the control files before the project is made, so a file Topolux cannot read is caught now
        and not after the photos are aligned. Returns the chosen columns (None: the header was enough),
        or False to stay in the wizard."""
        from topolux.io.control import ColumnsError, read_control

        columns = None
        for _ in range(2):
            try:
                read_control(points, observations if observations and observations.is_file() else None,
                             columns=columns)
                break
            except ColumnsError:
                if columns is not None:
                    break
                from topolux.gui.columns import ask_columns

                columns = ask_columns(self, points)
                if columns is None:
                    return False
                if self.control_crs is None and self.survey is not None:
                    self.control_crs = scan.control_crs(points, self.survey.gps, columns)
            except Exception as exc:  # noqa: BLE001 - shown to the user
                QMessageBox.warning(self, "Topolux", tr("Could not read the control points:\n{e}", e=exc))
                return False
        return columns

    def done(self, r):  # noqa: D102
        self.timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().done(r)
