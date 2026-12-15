"""Main window: a navigation rail on the left and one page per task.

Start (new, open, sample, recent projects) - Project (what it holds, quality,
outputs, coordinates, all settings) - Control points (marking ground control
and check points in the photos, their errors) - Process (stage timeline and log) - Map
(orthomosaic and elevation models) - 3D (point clouds) - Results (accuracy and
files).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import topolux
from topolux.gui import colmap_setup, i18n, icons, theme
from topolux.gui.control_page import ControlPage
from topolux.gui.draw_page import DrawPage
from topolux.gui.i18n import duration, tr
from topolux.gui.mapview import MapPage
from topolux.gui.process import ProcessPage, stage_title
from topolux.gui.project_page import ProjectPage
from topolux.gui.report_page import ReportPage
from topolux.gui.start import StartPage, forget_project, remember_project
from topolux.gui.viewer3d import ViewerPage
from topolux.gui.widgets import Chip, button, label

PAGES = (("start", "Home", "home"), ("project", "Project", "project"), ("control", "Points", "target"),
         ("process", "Process", "timeline"),
         ("map", "Map", "map"), ("view3d", "3D", "cube"), ("draw3d", "Draw 3D", "pen"),
         ("results", "Results", "report"))


class QueueHandler(logging.Handler):
    """Log records from any thread into a queue that the window drains."""

    def __init__(self, q: queue.Queue):
        super().__init__(logging.INFO)
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.q.put_nowait(self.format(record))
        except Exception:  # noqa: BLE001 - logging must not raise
            pass


class MainWindow(QMainWindow):
    def __init__(self, project_path: str | Path | None = None, check_colmap: bool = True):
        super().__init__()
        self.setWindowTitle("Topolux")
        self.setWindowIcon(icons.app_icon())
        self.resize(1360, 860)
        self.setMinimumSize(980, 640)
        self.project: topolux.Project | None = None
        self.job = None
        self.run_until: str | None = None
        self.run_paused = False  # the running job stops after the alignment for the marks
        self.dirty = False
        self.run_started = 0.0
        self.log_queue: queue.Queue = queue.Queue()
        self.log_handler = QueueHandler(self.log_queue)
        logging.getLogger("topolux").addHandler(self.log_handler)
        logging.getLogger("topolux").setLevel(logging.INFO)
        self._actions()
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self.tick = QTimer(self)
        self.tick.setInterval(1000)
        self.tick.timeout.connect(lambda: self.process.tick())
        self.tick.start()
        self._update_actions()
        if project_path:
            self.open_project(project_path)
        if check_colmap:
            QTimer.singleShot(600, lambda: colmap_setup.check_on_start(self))

    # -- actions and shortcuts -------------------------------------------------------
    def _actions(self):
        def act(text, slot, key=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            self.addAction(a)
            return a

        self.a_new = act(tr("New project"), self.new_project, "Ctrl+N")
        self.a_open = act(tr("Open project"), self.choose_project, "Ctrl+O")
        self.a_save = act(tr("Save"), self.save_project, "Ctrl+S")
        self.a_run = act(tr("Start processing"), lambda: self.run(pause=not self.control.paused), "F5")
        self.a_rerun = act(tr("Process all again"), lambda: self.run(force=("all",)), "Shift+F5")
        self.a_stop = act(tr("Stop"), self.stop, "Esc")
        self.a_report = act(tr("Open full report"), self.open_report)
        self.a_folder = act(tr("Open output folder"), self.open_workdir)
        for i, (key, _, _) in enumerate(PAGES):
            act("", lambda _=False, k=key: self.show_page(k), f"Ctrl+{i + 1}")

    # -- layout ----------------------------------------------------------------------
    def _build(self):
        c = theme.colors()
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        # navigation rail
        nav = QFrame()
        nav.setObjectName("nav")
        nav.setFixedWidth(84)
        nl = QVBoxLayout(nav)
        nl.setContentsMargins(8, 14, 8, 12)
        nl.setSpacing(4)
        logo = label()
        logo.setPixmap(icons.app_icon().pixmap(40, 40))
        logo.setAlignment(Qt.AlignHCenter)
        nl.addWidget(logo)
        nl.addSpacing(14)
        self.nav_buttons: dict[str, QToolButton] = {}
        for key, title, ico in PAGES:
            b = self._nav_button(tr(title), ico)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            nl.addWidget(b)
            self.nav_buttons[key] = b
        nl.addStretch(1)
        self.colmap_btn = self._nav_button("COLMAP", "chip", checkable=False)
        self.colmap_btn.setToolTip(tr("Which COLMAP is used, or download the official build"))
        self.colmap_btn.clicked.connect(lambda: colmap_setup.manage(self))
        nl.addWidget(self.colmap_btn)
        self.view_btn = self._nav_button(tr("View"), "moon" if c.name == "dark" else "sun", checkable=False)
        self.view_btn.setToolTip(tr("Theme and language"))
        self.view_btn.setPopupMode(QToolButton.InstantPopup)
        self.view_btn.setMenu(self._view_menu())
        nl.addWidget(self.view_btn)
        h.addWidget(nav)
        # header + pages
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(60)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 0, 18, 0)
        hl.setSpacing(10)
        self.h_title = label("Topolux", "h2")
        hl.addWidget(self.h_title)
        self.h_chip = Chip("")
        self.h_chip.hide()
        hl.addWidget(self.h_chip)
        hl.addStretch(1)
        self.h_progress = label("", "muted")
        hl.addWidget(self.h_progress)
        self.save_btn = button(tr("Save"), "flat", "check", self.save_project, tr("Save the settings (Ctrl+S)"))
        hl.addWidget(self.save_btn)
        self.run_btn = button(tr("Start processing"), "primary", "play",
                              lambda: self.run(pause=not self.control.paused),
                              tr("Run every step that is not up to date (F5)"))
        self.stop_btn = button(tr("Stop"), "danger", "stop", self.stop, tr("Stop after the current step (Esc)"))
        hl.addWidget(self.run_btn)
        hl.addWidget(self.stop_btn)
        rl.addWidget(header)
        self.pages = QStackedWidget()
        self.start = StartPage()
        self.start.new_requested.connect(self.new_project)
        self.start.open_requested.connect(self.choose_project)
        self.start.sample_requested.connect(self.make_sample)
        self.start.project_chosen.connect(self.open_project)
        self.project_page = ProjectPage()
        self.project_page.changed.connect(self._config_edited)
        self.control = ControlPage()
        self.control.files_changed.connect(self._control_files)
        self.control.align_requested.connect(lambda: self.run(until="georef"))
        self.control.continue_requested.connect(lambda: self.run(pause=False))
        self.process = ProcessPage()
        self.process.run_btn.clicked.connect(lambda: self.run(pause=not self.control.paused))
        self.process.rerun_btn.clicked.connect(lambda: self.run(force=("all",)))
        self.process.stop_btn.clicked.connect(self.stop)
        self.map = MapPage()
        self.viewer = ViewerPage()
        self.viewer.measurement_saved.connect(lambda: self.map.panel.reload())
        self.draw3d = DrawPage()
        self.draw3d.drawings_changed.connect(lambda: self.map.digitize.reload())
        self.map.seams.rebuild_requested.connect(lambda: self.run(until="ortho"))
        self.results = ReportPage()
        self.page_index = {}
        for key, w in (("start", self.start), ("project", self.project_page), ("control", self.control),
                       ("process", self.process),
                       ("map", self.map), ("view3d", self.viewer), ("draw3d", self.draw3d),
                       ("results", self.results)):
            self.page_index[key] = self.pages.addWidget(w)
        rl.addWidget(self.pages, 1)
        h.addWidget(right, 1)
        self.setCentralWidget(root)
        self.status = label("", "muted")
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().setSizeGripEnabled(False)
        # names the tests and older code use
        self.settings = self.project_page.settings
        self.overall = self.process.overall
        self.step_label = self.process.step_label
        self.outputs = self.results.outputs
        self.show_page("start")

    def _nav_button(self, text, ico, checkable=True) -> QToolButton:
        c = theme.colors()
        b = QToolButton()
        b.setProperty("nav", "true")
        b.setText(text)
        b.setIcon(icons.icon(ico, c.nav_text, 22, active=c.nav_active))
        b.setIconSize(QSize(22, 22))
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setCheckable(checkable)
        b.setAutoExclusive(checkable)
        b.setCursor(Qt.PointingHandCursor)
        b.setFixedWidth(68)
        b.setMinimumHeight(58)
        return b

    def _view_menu(self) -> QMenu:
        m = QMenu(self)
        s = QSettings("Topolux", "topolux")
        m.addSection(tr("Theme"))
        g = QActionGroup(m)
        cur = s.value("theme", "auto")
        for key, text in (("dark", tr("Dark")), ("light", tr("Light")), ("auto", tr("Same as the system"))):
            a = m.addAction(text)
            a.setCheckable(True)
            a.setChecked(cur == key)
            a.setActionGroup(g)
            a.triggered.connect(lambda _=False, k=key: self.set_theme(k))
        m.addSection(tr("Language"))
        g2 = QActionGroup(m)
        cur = s.value("language", "auto")
        for key, text in (("auto", tr("Same as the system")), *i18n.LANGUAGES.items()):
            a = m.addAction(text)
            a.setCheckable(True)
            a.setChecked(cur == key)
            a.setActionGroup(g2)
            a.triggered.connect(lambda _=False, k=key: self.set_language(k))
        return m

    def show_page(self, key: str):
        b = self.nav_buttons.get(key)
        if b is not None and not b.isEnabled():
            return
        self.pages.setCurrentIndex(self.page_index[key])
        if b is not None:
            b.setChecked(True)
        if key == "start":
            self.start.refresh()
        elif key == "view3d":
            self.viewer.ensure_loaded()
        elif key == "draw3d":
            self.draw3d.ensure_loaded()
        elif key == "control" and self.project is not None and self.control.cfg is not self.project.config:
            self._refresh_control()

    def current_page(self) -> str:
        i = self.pages.currentIndex()
        return next(k for k, v in self.page_index.items() if v == i)

    # -- theme and language: rebuild the window in place -----------------------------
    def set_theme(self, name: str):
        QSettings("Topolux", "topolux").setValue("theme", name)
        theme.apply(QApplication.instance(), name)
        self._rebuild()

    def set_language(self, code: str):
        QSettings("Topolux", "topolux").setValue("language", code)
        i18n.set_language(code)
        self._rebuild()

    def _rebuild(self):
        page = self.current_page()
        log = self.process.log_view.toPlainText()
        running = self.job is not None
        states = {n: (r.state, r.fraction, r.seconds) for n, r in self.process.rows.items()}
        for a in list(self.actions()):
            self.removeAction(a)
        self._actions()
        old = self.centralWidget()
        self._build()
        old.deleteLater()
        self.process.log_view.setPlainText(log)
        if self.project is not None:
            self.project_page.set_config(self.project.config)
            self.control.set_project(self.project.config, self._outputs())
            self._fill_stages()
            for n, (st, fr, secs) in states.items():
                self.process.set_stage(n, st, fr, secs)
            self._refresh_outputs()
            if running:
                self.process.set_running(True)
                self.process.run_started = self.run_started
                self.project_page.set_running(True)
                self.control.set_running(True)
        self._update_title()
        self._update_actions()
        self.show_page(page)

    # -- project ---------------------------------------------------------------------
    def new_project(self, images: str | None = None):
        if self.job is not None or not self._confirm_discard():
            return
        from topolux.gui.wizard import NewProjectWizard

        w = NewProjectWizard(self, images if isinstance(images, str) else None)
        if w.exec() and w.project_path:
            self.dirty = False
            self.open_project(w.project_path)
            if w.start_now and self.project is not None:
                self.run()

    def choose_project(self):
        start = QSettings("Topolux", "topolux").value("last_project", "")
        p, _ = QFileDialog.getOpenFileName(self, tr("Open project"), str(start),
                                           tr("Topolux project (*.toml)"))
        if p:
            self.open_project(p)

    def open_project(self, path):
        if self.job is not None or not self._confirm_discard():
            return
        path = Path(path)
        if path.is_dir():
            path = path / "topolux.toml"
        try:
            self.project = topolux.Project(path)
        except Exception as exc:  # noqa: BLE001 - any parse error is shown
            if not path.exists():
                forget_project(path)
                self.start.refresh()
            QMessageBox.critical(self, "Topolux", tr("Could not open {p}:\n{e}", p=path, e=exc))
            return
        remember_project(self.project.path)
        self.dirty = False
        self.project_page.set_config(self.project.config, rescan=True)
        self.control.set_project(self.project.config, self._outputs())
        self._fill_stages()
        self._refresh_outputs()
        self._update_title()
        self._update_actions()
        self.log(tr("Opened {p}", p=self.project.path))
        self.show_page("results" if self._has_results() else "project")

    def _has_results(self) -> bool:
        try:
            return bool(self.project and "report" in self.project.outputs())
        except Exception:  # noqa: BLE001
            return False

    def save_project(self) -> bool:
        if self.project is None or self.job is not None:
            return False
        if not self.project_page.apply_toml_if_edited():
            return False
        self.project.save()
        self.dirty = False
        self._update_title()
        self._update_actions()
        self.log(tr("Saved {p}", p=self.project.path))
        return True

    def _config_edited(self, cfg):
        old = self.project.config
        self.project.config = cfg
        self.project._pipeline = None
        self.dirty = True
        self._fill_stages()
        self._update_title()
        self._update_actions()
        if (old.control.file, old.control.observations, old.control.crs, old.project.images) != (
                cfg.control.file, cfg.control.observations, cfg.control.crs, cfg.project.images):
            self._refresh_control()

    def _refresh_control(self, reload: bool = True):
        if self.project is not None:
            self.control.set_project(self.project.config, self._outputs(), reload=reload)

    def _outputs(self) -> dict:
        try:
            return self.project.outputs() if self.project is not None else {}
        except Exception:  # noqa: BLE001 - no manifest yet
            return {}

    def _control_files(self, points, marks, crs):
        """The control page saved the points and marks: point the project at those files and save it."""
        if self.project is None:
            return
        from topolux.gui import fields as F

        cfg = self.project.config
        base = cfg.base_dir
        for key, value in (("control.file", F.relative_path(Path(points), base)),
                           ("control.observations", F.relative_path(Path(marks), base)),
                           ("control.format", "auto"), ("control.crs", crs)):
            cfg = F.with_value(cfg, key, value)
        self.project.config = cfg
        self.project._pipeline = None
        self.project_page.set_config(cfg)
        self.control.cfg = cfg
        self._fill_stages()
        if self.job is None and not self.dirty:
            self.project.save()
            self.log(tr("Saved {p}", p=self.project.path))
        else:
            self.dirty = True
        self._update_title()
        self._update_actions()

    def _confirm_discard(self) -> bool:
        if not self.dirty or self.project is None:
            return True
        r = QMessageBox.question(self, "Topolux", tr("Save the changed settings first?"),
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        if r == QMessageBox.Discard:
            self.dirty = False
            return True
        return False

    def make_sample(self):
        """Render the synthetic sample survey into a folder and open it."""
        from topolux.sample import make_sample

        docs = Path.home() / "Documents"
        root = (docs if docs.is_dir() else Path.home()) / "Topolux" / "sample"
        if (root / "topolux.toml").exists():
            return self.open_project(root / "topolux.toml")
        state = {"f": 0.0, "error": None}

        def work():
            try:
                make_sample(root, progress=lambda f: state.__setitem__("f", f))
            except Exception as exc:  # noqa: BLE001 - shown to the user
                state["error"] = exc

        t = threading.Thread(target=work, name="topolux-sample", daemon=True)
        dlg = QProgressDialog(tr("Making the sample survey…"), "", 0, 1000, self)
        dlg.setWindowTitle(tr("Try the sample"))
        dlg.setCancelButton(None)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        t.start()
        while t.is_alive():
            dlg.setValue(int(1000 * state["f"]))
            QApplication.processEvents()
            t.join(0.05)
        dlg.close()
        if state["error"] is not None:
            QMessageBox.warning(self, "Topolux", tr("Could not make the sample:\n{e}", e=state["error"]))
            return
        self.open_project(root / "topolux.toml")
        self.log(tr("The sample survey is in {p}", p=root))

    # -- running ---------------------------------------------------------------------
    def run(self, force=(), until: str | None = None, pause: bool = True):
        """Run the project. A whole run stops after the alignment while the control points are not
        marked yet (``[control] pause``) and opens the Points page; ``pause=False`` runs through."""
        if self.project is None or self.job is not None:
            return
        if colmap_setup.downloading(self):
            QMessageBox.information(self, "Topolux", tr("COLMAP is still downloading; start again when it has "
                                                        "finished."))
            return
        if not self.project_page.apply_toml_if_edited():
            self.show_page("project")
            self.project_page.setCurrentIndex(1)
            return
        if self.dirty:
            self.save_project()
        self.run_paused = False
        if pause and until is None and not force:
            try:
                reason = self.project.pause_reason()
            except Exception:  # noqa: BLE001 - runs through when the points cannot be read
                reason = None
            if reason:
                from topolux.api import PAUSE_AFTER

                until, self.run_paused = PAUSE_AFTER, True
                self.log(tr("The control points are not marked yet: processing stops after the alignment so "
                            "you can mark them."))
        self.control.set_paused(False)
        self._fill_stages()
        self.project_page.set_running(True)
        self.control.set_running(True)
        self.run_until = until
        self.run_started = time.monotonic()
        self.process.set_running(True)
        self.process.headline.setText(tr("Processing"))
        self.job = self.project.start(force=force, until=until, pause=False)
        self.log(tr("Processing started"))
        self.show_page("process")
        self._update_actions()

    def stop(self):
        if self.job is not None:
            self.job.cancel()
            self.step_label.setText(tr("Stopping after the current step…"))

    def _poll(self):
        while True:
            try:
                self.process.log(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if self.job is None:
            return
        for ev in self.job.poll():
            self._on_event(ev)
        if not self.job.running and self.job.wait(0):
            for ev in self.job.poll():
                self._on_event(ev)
            self._finished()

    def _on_event(self, ev):
        k = ev.kind
        p = self.process
        if k == "run_start":
            if ev.data.get("parts"):  # the block runs in parts: split, submodels, merge
                p.set_stages([{"stage": s, "enabled": True, "done": False} for s in ev.data.get("stages", [])])
                part = ev.data["parts"]
                self.log(tr("The block needs about {e} GB of memory, {b} GB are allowed: it is processed in "
                            "parts of about {n} photos.", e=part["estimate_gb"], b=part["budget_gb"],
                            n=part["per_part"]))
            for name in ev.data.get("stages", []):
                p.set_stage(name, "pending", 0.0)
        elif k == "stage_skip":
            off = ev.message == "disabled"
            p.set_stage(ev.stage, "disabled" if off else "skipped", 0.0 if off else 1.0)
        elif k == "stage_start":
            p.set_stage(ev.stage, "running", 0.0)
            p.step_label.setText(stage_title(ev.stage)[0] + "…")
        elif k == "stage_progress":
            msg = ev.message
            if ev.data.get("part_stage"):  # a step inside one part of a run in parts
                inner = stage_title(ev.data["part_stage"])[0]
                pos = (tr("Part {k} of {n}", k=ev.data["part"], n=ev.data["parts"]) + ": "
                       if ev.data.get("parts") else "")
                msg = pos + inner + (f": {ev.data['part_message']}" if ev.data.get("part_message") else "")
            p.set_stage(ev.stage, "running", ev.fraction, None, msg or None)
            if msg:
                p.step_label.setText(f"{stage_title(ev.stage)[0]}: {msg}")
        elif k == "stage_done":
            p.set_stage(ev.stage, "done", 1.0, ev.data.get("seconds"))
            if ev.stage in ("dsm", "dtm", "ortho", "dense", "classify", "report", "merge"):
                self._refresh_outputs()
        elif k == "stage_error":
            p.set_stage(ev.stage, "failed", None, None, ev.message or None)
        elif k == "cancelled" and ev.stage:
            p.set_stage(ev.stage, "cancelled", None)
        p.update_overall()
        self.h_progress.setText(f"{self.overall.value() / 10:.0f} %")

    def _finished(self):
        job, self.job = self.job, None
        secs = time.monotonic() - self.run_started
        self.project_page.set_running(False)
        self.control.set_running(False)
        self.process.set_running(False)
        msg = {"done": tr("Finished in {t}", t=duration(secs)), "cancelled": tr("Stopped"),
               "failed": tr("Failed: {e}", e=job.error)}.get(job.state, job.state)
        self.process.headline.setText({"done": tr("All done"), "cancelled": tr("Stopped"),
                                       "failed": tr("Processing failed")}.get(job.state, msg))
        self.step_label.setText(msg)
        self.h_progress.clear()
        self.log(msg)
        self.status.setText(msg)
        self._refresh_outputs()
        self._update_actions()
        until, self.run_until = self.run_until, None
        self._refresh_control()
        if self.run_paused and job.state == "done":
            self.control.set_paused(True)
            self.process.headline.setText(tr("Mark the control points"))
            self.step_label.setText(tr("Aligned; waiting for the control point marks"))
        if job.state == "done" and self.current_page() == "process":
            nxt = "control" if until == "georef" else "results"
            QTimer.singleShot(1500 if nxt == "results" else 300,
                              lambda: self.current_page() == "process" and self.show_page(nxt))
        if job.state == "failed":
            QMessageBox.warning(self, "Topolux", tr("Processing failed:\n{e}\n\nThe log on the Process page has "
                                                    "the details.", e=job.error))

    def _fill_stages(self):
        if self.project is None:
            self.process.set_stages([])
            return
        try:
            status = self.project.status()
        except Exception as exc:  # noqa: BLE001 - e.g. a plugin missing in this install
            self.log(tr("Cannot list the steps: {e}", e=exc))
            return
        self.process.n_images = len(self.project_page.survey.images) if self.project_page.survey else 0
        self.process.set_stages(status)

    def stage_state(self, name) -> str | None:
        return self.process.stage_state(name)

    # -- outputs ---------------------------------------------------------------------
    def _refresh_outputs(self):
        outs, wd = {}, None
        if self.project is not None:
            wd = self.project.config.workdir
            try:
                outs = self.project.outputs()
            except Exception:  # noqa: BLE001 - no manifest yet
                outs = {}
        self.map.set_outputs(outs, wd, self.project)
        self.viewer.set_outputs(outs, active=self.current_page() == "view3d", project=self.project)
        self.draw3d.set_outputs(outs, active=self.current_page() == "draw3d", project=self.project)
        self.results.set_results(outs, wd, self.project)
        self._update_actions()

    @property
    def preview_pick(self):
        return self.map.layer_pick

    def open_report(self):
        p = self.project.outputs().get("report") if self.project else None
        if p:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def open_workdir(self):
        if self.project:
            self.project.config.workdir.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.config.workdir)))

    # -- misc ------------------------------------------------------------------------
    def log(self, text: str):
        self.process.log(f"{time.strftime('%H:%M:%S')} {text}")

    def _update_title(self):
        name = self.project.config.project.name if self.project else ""
        self.setWindowTitle(f"Topolux — {name}{' *' if self.dirty else ''}" if name else "Topolux")
        self.h_title.setText(name or "Topolux")
        self.h_chip.set(tr("Unsaved changes"), "chip-warn")
        self.h_chip.setVisible(self.dirty)

    def _update_actions(self):
        has, running = self.project is not None, self.job is not None
        for a in (self.a_save, self.a_run, self.a_rerun, self.a_folder):
            a.setEnabled(has and not running)
        for a in (self.a_new, self.a_open):
            a.setEnabled(not running)
        self.a_stop.setEnabled(running)
        report = False
        if has and not running:
            try:
                report = "report" in self.project.outputs()
            except Exception:  # noqa: BLE001
                report = False
        self.a_report.setEnabled(report)
        self.save_btn.setVisible(has and self.dirty and not running)
        self.run_btn.setVisible(has and not running)
        self.stop_btn.setVisible(running)
        self.run_btn.setText(tr("Continue processing") if self.control.paused
                             else tr("Process again") if report else tr("Start processing"))
        for key in ("project", "control", "process", "map", "view3d", "draw3d", "results"):
            self.nav_buttons[key].setEnabled(has)
        self.process.run_btn.setEnabled(has and not running)
        self.process.rerun_btn.setEnabled(has and not running)

    def closeEvent(self, ev):  # noqa: N802 - Qt naming
        if self.job is not None:
            if QMessageBox.question(self, "Topolux", tr("Processing is running. Stop it and quit?")) \
                    != QMessageBox.Yes:
                ev.ignore()
                return
            self.job.cancel()
            self.job.wait(10)
        if not self._confirm_discard():
            ev.ignore()
            return
        logging.getLogger("topolux").removeHandler(self.log_handler)
        ev.accept()
