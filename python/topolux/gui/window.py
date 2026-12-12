"""Main window: project settings, run with live progress, outputs and previews."""

from __future__ import annotations

import logging
import queue
import time
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QFont, QKeySequence
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import topolux
from topolux.core.config import dump_config
from topolux.gui import colmap_setup
from topolux.gui import fields as F
from topolux.gui.imageview import ImageView
from topolux.gui.settings import SettingsPanel

STATE_TEXT = {"pending": "", "skipped": "up to date", "running": "running", "done": "done", "failed": "failed",
              "cancelled": "stopped", "disabled": "off", "cached": "done earlier"}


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
    def __init__(self, project_path: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("Topolux")
        self.resize(1280, 820)
        self.project: topolux.Project | None = None
        self.job = None
        self.dirty = False
        self.run_started = 0.0
        self.log_queue: queue.Queue = queue.Queue()
        self.log_handler = QueueHandler(self.log_queue)
        logging.getLogger("topolux").addHandler(self.log_handler)
        logging.getLogger("topolux").setLevel(logging.INFO)
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self._update_actions()
        if project_path:
            self.open_project(project_path)
        QTimer.singleShot(400, lambda: colmap_setup.check_on_start(self))

    # -- layout ---------------------------------------------------------------
    def _build(self):
        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)

        def act(text, slot, key=None, tip=""):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            a.setToolTip(tip or text)
            tb.addAction(a)
            return a

        self.a_new = act("New", self.new_project, "Ctrl+N", "Create a project in a folder")
        self.a_open = act("Open", self.choose_project, "Ctrl+O", "Open a topolux.toml project")
        self.a_save = act("Save", self.save_project, "Ctrl+S", "Save the settings to topolux.toml")
        tb.addSeparator()
        self.a_run = act("Run", lambda: self.run(), "F5", "Run every stage that is not up to date")
        self.a_rerun = act("Run all again", lambda: self.run(force=("all",)), "Shift+F5", "Run every stage again")
        self.a_stop = act("Stop", self.stop, "Esc", "Stop after the current step")
        tb.addSeparator()
        self.a_report = act("Report", self.open_report, None, "Open the quality report")
        self.a_folder = act("Output folder", self.open_workdir, None, "Open the output folder")
        tb.addSeparator()
        self.a_colmap = act("COLMAP", lambda: colmap_setup.manage(self), None,
                            "Show which COLMAP is used, or download the official build")

        self.settings = SettingsPanel()
        self.settings.changed.connect(self._config_edited)

        right = QTabWidget()
        self.tabs = right
        # run tab
        run = QWidget()
        rl = QVBoxLayout(run)
        self.overall = QProgressBar()
        self.overall.setRange(0, 1000)
        self.overall.setFormat("%p %")
        rl.addWidget(self.overall)
        self.stage_table = QTableWidget(0, 4)
        self.stage_table.setHorizontalHeaderLabels(["Stage", "State", "Progress", "Time"])
        self.stage_table.verticalHeader().setVisible(False)
        self.stage_table.verticalHeader().setDefaultSectionSize(24)
        self.stage_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.stage_table.setSelectionMode(QTableWidget.NoSelection)
        hh = self.stage_table.horizontalHeader()
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        rl.addWidget(self.stage_table, 2)
        self.step_label = QLabel()
        rl.addWidget(self.step_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.Monospace)
        self.log_view.setFont(mono)
        rl.addWidget(self.log_view, 3)
        right.addTab(run, "Run")
        # outputs tab
        out = QWidget()
        ol = QVBoxLayout(out)
        self.outputs = QListWidget()
        self.outputs.itemDoubleClicked.connect(lambda it: self._open_path(it.data(Qt.UserRole)))
        ol.addWidget(QLabel("Double-click a file to open it."))
        ol.addWidget(self.outputs)
        right.addTab(out, "Outputs")
        # preview tab
        prev = QWidget()
        pl = QVBoxLayout(prev)
        row = QHBoxLayout()
        self.preview_pick = QComboBox()
        self.preview_pick.currentIndexChanged.connect(self._show_preview)
        row.addWidget(QLabel("Show"))
        row.addWidget(self.preview_pick, 1)
        pl.addLayout(row)
        self.image = ImageView()
        pl.addWidget(self.image, 1)
        right.addTab(prev, "Preview")
        # project file tab
        tf = QWidget()
        tl = QVBoxLayout(tf)
        self.toml = QPlainTextEdit()
        self.toml.setFont(mono)
        tl.addWidget(self.toml)
        brow = QHBoxLayout()
        self.toml_status = QLabel()
        apply = QPushButton("Apply")
        apply.clicked.connect(self._apply_toml)
        brow.addWidget(self.toml_status, 1)
        brow.addWidget(apply)
        tl.addLayout(brow)
        right.addTab(tf, "Project file")
        right.currentChanged.connect(self._tab_changed)

        split = QSplitter()
        split.addWidget(self.settings)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 880])
        self.setCentralWidget(split)
        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)

    # -- project ----------------------------------------------------------------
    def new_project(self):
        d = QFileDialog.getExistingDirectory(self, "Project folder")
        if not d:
            return
        imgs = QFileDialog.getExistingDirectory(self, "Images folder", d)
        if not imgs:
            return
        images = F.relative_path(Path(imgs), Path(d)).as_posix()
        try:
            p = topolux.Project.create(d, images=images, name=Path(d).name)
        except FileExistsError:
            p = Path(d) / "topolux.toml"
            if QMessageBox.question(self, "Topolux", f"{p} exists. Open it?") != QMessageBox.Yes:
                return
            return self.open_project(p)
        self.open_project(p.path)

    def choose_project(self):
        start = QSettings("Topolux", "topolux").value("last_project", "")
        p, _ = QFileDialog.getOpenFileName(self, "Open project", str(start), "Topolux project (*.toml)")
        if p:
            self.open_project(p)

    def open_project(self, path):
        if not self._confirm_discard():
            return
        try:
            self.project = topolux.Project(path)
        except Exception as exc:  # noqa: BLE001 - any parse error is shown
            QMessageBox.critical(self, "Topolux", f"Could not open {path}:\n{exc}")
            return
        QSettings("Topolux", "topolux").setValue("last_project", str(self.project.path))
        self.dirty = False
        self.settings.set_config(self.project.config)
        self._fill_stages()
        self._refresh_outputs()
        self._update_title()
        self._update_actions()
        self.log(f"Opened {self.project.path}")

    def save_project(self) -> bool:
        if self.project is None:
            return False
        if not self._apply_toml_if_edited():
            return False
        self.project.save()
        self.dirty = False
        self._update_title()
        self.log(f"Saved {self.project.path}")
        return True

    def _config_edited(self, cfg):
        self.project.config = cfg
        self.project._pipeline = None
        self.dirty = True
        self._fill_stages()
        self._update_title()

    def _confirm_discard(self) -> bool:
        if not self.dirty or self.project is None:
            return True
        r = QMessageBox.question(self, "Topolux", "Save the changed settings first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def _tab_changed(self, i):
        if self.tabs.tabText(i) == "Project file" and self.project is not None:
            self.toml.setPlainText(dump_config(self.project.config))
            self.toml.document().setModified(False)
            self.toml_status.clear()

    def _apply_toml(self) -> bool:
        if self.project is None:
            return False
        try:
            cfg = F.config_from_toml(self.toml.toPlainText(), self.project.config.base_dir)
        except ValueError as exc:
            self.toml_status.setText(f"Not applied: {exc}")
            self.toml_status.setStyleSheet("color: #c33;")
            return False
        self.toml_status.setText("Applied")
        self.toml_status.setStyleSheet("")
        self.toml.document().setModified(False)
        self.settings.set_config(cfg)
        self._config_edited(cfg)
        return True

    def _apply_toml_if_edited(self) -> bool:
        if self.toml.document().isModified():
            return self._apply_toml()
        return True

    # -- running ----------------------------------------------------------------
    def run(self, force=()):
        if self.project is None or self.job is not None:
            return
        if colmap_setup.downloading(self):
            QMessageBox.information(self, "Topolux", "COLMAP is still downloading; run again when it has finished.")
            return
        if not self._apply_toml_if_edited():
            self.tabs.setCurrentIndex(3)
            return
        if self.dirty:
            self.save_project()
        self._fill_stages()
        self.settings.setEnabled(False)
        self.run_started = time.monotonic()
        self.job = self.project.start(force=force)
        self.log("Run started")
        self.tabs.setCurrentIndex(0)
        self._update_actions()

    def stop(self):
        if self.job is not None:
            self.job.cancel()
            self.step_label.setText("Stopping after the current step…")

    def _poll(self):
        while True:
            try:
                self.log_view.appendPlainText(self.log_queue.get_nowait())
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
        if k == "run_start":
            for name in ev.data.get("stages", []):
                self._set_stage(name, "pending", 0.0)
        elif k == "stage_skip":
            off = ev.message == "disabled"
            self._set_stage(ev.stage, "disabled" if off else "skipped", 0.0 if off else 1.0)
        elif k == "stage_start":
            self._set_stage(ev.stage, "running", 0.0)
            self.step_label.setText(f"{ev.stage}…")
        elif k == "stage_progress":
            if ev.fraction is not None:
                self._set_stage(ev.stage, "running", ev.fraction)
            if ev.message:
                self.step_label.setText(f"{ev.stage}: {ev.message}")
        elif k == "stage_done":
            self._set_stage(ev.stage, "done", 1.0, ev.data.get("seconds"))
        elif k == "stage_error":
            self._set_stage(ev.stage, "failed", None)
        elif k == "cancelled" and ev.stage:
            self._set_stage(ev.stage, "cancelled", None)
        self._update_overall()

    def _finished(self):
        job, self.job = self.job, None
        secs = time.monotonic() - self.run_started
        self.settings.setEnabled(True)
        msg = {"done": f"Finished in {secs:.1f} s", "cancelled": "Stopped",
               "failed": f"Failed: {job.error}"}.get(job.state, job.state)
        self.step_label.setText(msg)
        self.log(msg)
        self.status.setText(msg)
        self._refresh_outputs()
        self._update_actions()
        if job.state == "failed":
            QMessageBox.warning(self, "Topolux", f"The run failed:\n{job.error}\n\nThe log has the details.")

    # -- stage table --------------------------------------------------------------
    def _fill_stages(self):
        t = self.stage_table
        t.setRowCount(0)
        self.rows: dict[str, int] = {}
        if self.project is None:
            return
        try:
            status = self.project.status()
        except Exception as exc:  # noqa: BLE001 - e.g. a plugin missing in this install
            self.log(f"Cannot list stages: {exc}")
            return
        for st in status:
            r = t.rowCount()
            t.insertRow(r)
            self.rows[st["stage"]] = r
            t.setItem(r, 0, QTableWidgetItem(st["stage"]))
            t.setItem(r, 1, QTableWidgetItem())
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setMaximumHeight(14)
            t.setCellWidget(r, 2, bar)
            t.setItem(r, 3, QTableWidgetItem())
            if not st["enabled"]:
                self._set_stage(st["stage"], "disabled", 0.0)
            elif st["done"]:
                self._set_stage(st["stage"], "cached", 1.0, st.get("seconds"))
        t.resizeColumnToContents(0)
        self._update_overall()

    def _set_stage(self, name, state, fraction, seconds=None):
        r = getattr(self, "rows", {}).get(name)
        if r is None:
            return
        t = self.stage_table
        t.item(r, 1).setText(STATE_TEXT.get(state, state))
        t.item(r, 1).setData(Qt.UserRole, state)
        bar = t.cellWidget(r, 2)
        if fraction is not None:
            bar.setValue(int(1000 * max(0.0, min(1.0, fraction))))
        if seconds is not None:
            t.item(r, 3).setText(f"{seconds:.1f} s")
        color = {"failed": Qt.red, "cancelled": Qt.darkYellow, "disabled": Qt.gray}.get(state)
        t.item(r, 1).setForeground(color if color is not None else self.palette().text())

    def stage_state(self, name) -> str | None:
        r = getattr(self, "rows", {}).get(name)
        return None if r is None else self.stage_table.item(r, 1).data(Qt.UserRole)

    def _update_overall(self):
        t = self.stage_table
        active = [r for r in range(t.rowCount()) if t.item(r, 1).data(Qt.UserRole) != "disabled"]
        if not active:
            self.overall.setValue(0)
            return
        total = sum(t.cellWidget(r, 2).value() for r in active)
        self.overall.setValue(total // len(active))

    # -- outputs ------------------------------------------------------------------
    def _refresh_outputs(self):
        self.outputs.clear()
        self.preview_pick.blockSignals(True)
        self.preview_pick.clear()
        if self.project is None:
            self.preview_pick.blockSignals(False)
            return
        try:
            outs = self.project.outputs()
        except Exception:  # noqa: BLE001 - no manifest yet
            outs = {}
        for key, path in sorted(outs.items()):
            it = QListWidgetItem(f"{key}  —  {path}")
            it.setData(Qt.UserRole, str(path))
            self.outputs.addItem(it)
        wd = self.project.config.workdir
        for p in sorted(wd.glob("*/*preview*.png")) if wd.exists() else []:
            self.preview_pick.addItem(p.parent.name, str(p))
        self.preview_pick.blockSignals(False)
        if self.preview_pick.count():
            i = max(0, self.preview_pick.findText("ortho"))
            self.preview_pick.setCurrentIndex(i)
            self._show_preview(i)
        else:
            self.image.clear()
        self._update_actions()

    def _show_preview(self, i):
        p = self.preview_pick.itemData(i)
        if p:
            self.image.show_file(p)

    def open_report(self):
        p = self.project.outputs().get("report") if self.project else None
        if p:
            self._open_path(p)

    def open_workdir(self):
        if self.project:
            self.project.config.workdir.mkdir(parents=True, exist_ok=True)
            self._open_path(self.project.config.workdir)

    def _open_path(self, p):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    # -- misc ---------------------------------------------------------------------
    def log(self, text: str):
        self.log_view.appendPlainText(f"{time.strftime('%H:%M:%S')} {text}")

    def _update_title(self):
        name = self.project.config.project.name if self.project else ""
        self.setWindowTitle(f"Topolux — {name}{' *' if self.dirty else ''}" if name else "Topolux")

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

    def closeEvent(self, ev):  # noqa: N802 - Qt naming
        if self.job is not None:
            if QMessageBox.question(self, "Topolux", "A run is in progress. Stop it and quit?") != QMessageBox.Yes:
                ev.ignore()
                return
            self.job.cancel()
            self.job.wait(10)
        if not self._confirm_discard():
            ev.ignore()
            return
        logging.getLogger("topolux").removeHandler(self.log_handler)
        ev.accept()
