"""Project page: what the project holds, the quality preset, the outputs, the
coordinate system and the control points. Every other option is one click
away under "All settings", together with the project file itself."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from topolux import scenarios as SC
from topolux.core.config import Config, dump_config
from topolux.gui import fields as F
from topolux.gui import presets, scan, theme
from topolux.gui.check_card import CheckCard
from topolux.gui.crs import CrsPicker
from topolux.gui.crs import describe as crs_describe
from topolux.gui.i18n import number, tr
from topolux.gui.settings import SettingsPanel
from topolux.gui.widgets import Card, Chip, ChoiceButton, StatCard, Switch, button, label

_pool = ThreadPoolExecutor(1, thread_name_prefix="topolux-scan")

POSITION_SOURCES = [("exif", "From the photos (GPS or RTK)"), ("file", "From a file (RTK/PPK)"),
                    ("gnss", "Computed from raw GNSS data"), ("none", "Not used")]
GEOGRAPHIC_3D = "EPSG:4979"


def parse_lever_arm(text: str) -> list[float]:
    """Three numbers separated by commas, semicolons or spaces; empty means no offset."""
    parts = [p for p in text.replace(";", " ").replace(",", " ").split() if p]
    if not parts:
        return [0.0, 0.0, 0.0]
    if len(parts) != 3:
        raise ValueError(tr("Enter three numbers: x, y, z in metres"))
    return [float(p) for p in parts]


def lever_arm_text(values) -> str:
    return "" if not any(values) else ", ".join(f"{v:g}" for v in values)


def survey_project(cfg: Config) -> scan.SurveyScan:
    """Scan the photos of a project (all its photo folders) and count its control and check points."""
    folder = cfg.project.images if Path(cfg.project.images).is_absolute() else cfg.base_dir / cfg.project.images
    from topolux.closerange.video import project_videos
    from topolux.stages.importer import gather_images

    try:
        photos, copies = gather_images(cfg, keep_excluded=True)
    except Exception:  # noqa: BLE001 - e.g. a missing image list: the folder alone
        photos, copies = None, []
    s = scan.scan_folder(folder, None, 8, cfg.project.recursive, images=photos)
    s.copies = len(copies)
    if copies:
        s.warnings.append(("{n} photos are second copies of photos in another folder and are left out (e.g. "
                           "{f}).", {"n": len(copies), "f": copies[0].skipped.name}))
    try:
        s.videos = project_videos(cfg)
    except Exception:  # noqa: BLE001 - shown without videos
        s.videos = []
    s.n_gcp = s.n_cp = None
    if cfg.control.file:
        try:
            from topolux.io.control import read_control

            f = Path(cfg.control.file)
            pts = read_control(f if f.is_absolute() else cfg.base_dir / f, None, cfg.control.format,
                               columns=cfg.control.columns).points
            s.n_gcp = sum(p.role == "gcp" for p in pts.values())
            s.n_cp = sum(p.role == "cp" for p in pts.values())
            s.control_crs = scan.guess_control_crs([p.xyz for p in pts.values() if p.surveyed], s.gps)
        except Exception:  # noqa: BLE001 - a broken file shows as "file set"
            pass
    return s


def crs_items(lat=None, lon=None, current: str | None = None) -> list[tuple[str | None, str]]:
    """Coordinate systems for the picker: the suggestions for the area, then the current one."""
    items = [(c, t if c else tr(t)) for c, t in scan.suggest_crs(lat, lon)]
    if current and all(c != current for c, _ in items):
        items.insert(0, (current, f"{current} – {scan.crs_name(current) or tr('custom')}"))
    if all(c is not None for c, _ in items):
        items.append((None, tr("Automatic (UTM zone of the area)")))
    return items


class PathRow(QWidget):
    """A file field with a browse button and a clear button."""

    edited = Signal(object)

    def __init__(self, placeholder: str, filt: str, parent=None):
        super().__init__(parent)
        self.filt = filt
        self.base = Path.cwd()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.editingFinished.connect(self._typed)
        lay.addWidget(self.edit, 1)
        lay.addWidget(button(tr("Browse…"), "flat", "folder", self._browse))
        self._value = None

    def set(self, path: Path | None, base: Path):
        self.base = base
        self._value = path
        self.edit.setText("" if path is None else F.relative_path(Path(path), base).as_posix())

    def _typed(self):
        t = self.edit.text().strip()
        new = Path(t) if t else None
        if new != self._value:
            self._value = new
            self.edited.emit(new)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, tr("Choose a file"), str(self.base), self.filt)
        if p:
            self.edit.setText(F.relative_path(Path(p), self.base).as_posix())
            self._typed()


class FolderList(QWidget):
    """The photo folders of a project: the main one, more folders (e.g. a second flight) and whether
    their sub folders count. ``edited(key, value)`` gives the changed setting."""

    edited = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.base = Path.cwd()
        self.extra: list[Path] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.rows = QVBoxLayout()
        self.rows.setSpacing(4)
        lay.addLayout(self.rows)
        bottom = QHBoxLayout()
        self.add_btn = button(tr("Add folder…"), "flat", "folder", self._add,
                              tr("Photos of another flight or camera, processed together with these"))
        bottom.addWidget(self.add_btn)
        self.recursive = Switch(tr("Include sub folders"))
        self.recursive.setToolTip(tr("Also take the photos in the sub folders of each folder"))
        self.recursive.toggled.connect(lambda on: self.edited.emit("project.recursive", on))
        bottom.addWidget(self.recursive)
        bottom.addStretch(1)
        lay.addLayout(bottom)

    def set_config(self, cfg: Config):
        self.base = cfg.base_dir
        self.extra = list(cfg.project.extra_images)
        while self.rows.count():
            item = self.rows.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.rows.addWidget(self._row(cfg.resolve(cfg.project.images), None))
        for i, f in enumerate(self.extra):
            self.rows.addWidget(self._row(cfg.resolve(f), i))
        self.recursive.blockSignals(True)
        self.recursive.setChecked(cfg.project.recursive)
        self.recursive.blockSignals(False)

    def _row(self, path: Path, index: int | None) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        text = label(str(path), "muted" if path.is_dir() else "error", selectable=True)
        if not path.is_dir():
            text.setToolTip(tr("This folder does not exist"))
        h.addWidget(text, 1)
        if index is None:
            h.addWidget(label(tr("Main folder"), "muted"))
        else:
            h.addWidget(button(tr("Remove"), "flat", "x", lambda _=False, i=index: self._remove(i),
                               tr("Leave the photos of this folder out of the project")))
        return w

    def _add(self):
        d = QFileDialog.getExistingDirectory(self, tr("Choose a photo folder"), str(self.base))
        if d:
            new = F.relative_path(Path(d), self.base)
            if new not in self.extra:
                self.edited.emit("project.extra_images", [*self.extra, new])

    def _remove(self, i: int):
        self.edited.emit("project.extra_images", [p for k, p in enumerate(self.extra) if k != i])


class OverviewView(QWidget):
    """The everyday view of a project."""

    edited = Signal(str, object)  # config key, value
    preset_chosen = Signal(str)
    mode_chosen = Signal(str)
    output_toggled = Signal(str, bool)
    scenario_chosen = Signal(str)  # key, "" for none
    scenario_save_requested = Signal()
    scenario_import_requested = Signal()
    advanced_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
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
        col.setSpacing(2)
        self.name = label("", "title")
        col.addWidget(self.name)
        self.where = label("", "muted", selectable=True)
        col.addWidget(self.where)
        head.addLayout(col, 1)
        self.folder_btn = button(tr("Open folder"), "flat", "folder")
        head.addWidget(self.folder_btn)
        self.adv_btn = button(tr("All settings"), None, "sliders", self.advanced_requested.emit)
        head.addWidget(self.adv_btn)
        lay.addLayout(head)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.c_photos = StatCard(tr("Photos"), "image")
        self.c_pos = StatCard(tr("Positions"), "pin")
        self.c_crs = StatCard(tr("Coordinate system"), "globe")
        self.c_gcp = StatCard(tr("Ground control"), "target")
        for i, c in enumerate((self.c_photos, self.c_pos, self.c_crs, self.c_gcp)):
            grid.addWidget(c, 0, i)
        lay.addLayout(grid)
        self.notes = label("", "warn", wrap=True)
        self.notes.hide()
        lay.addWidget(self.notes)
        fc = Card(tr("Photo folders"), tr("Add the folder of each flight; a photo that is in two folders is used "
                                          "once."))
        self.folders = FolderList()
        self.folders.edited.connect(self.edited.emit)
        fc.add(self.folders)
        lay.addWidget(fc)
        self.check = CheckCard()
        lay.addWidget(self.check)
        # scenario
        sc = Card(tr("Scenario"), tr("A ready setup for a kind of work: which steps run and with which settings. "
                                     "Save your own settings as a scenario to use them in other projects."))
        self.sc_chip = Chip("")
        self.sc_chip.hide()
        sc.header.addWidget(self.sc_chip)
        srow = QHBoxLayout()
        srow.setSpacing(8)
        self.sc_combo = QComboBox()
        self.sc_combo.setMinimumWidth(260)
        self.sc_combo.activated.connect(lambda i: self.scenario_chosen.emit(self.sc_combo.itemData(i) or ""))
        srow.addWidget(self.sc_combo, 1)
        self.sc_again = button(tr("Apply again"), "flat", "refresh",
                               lambda: self.scenario_chosen.emit(self.sc_combo.currentData() or ""),
                               tr("Set the changed settings back to the scenario's"))
        self.sc_again.hide()
        srow.addWidget(self.sc_again)
        srow.addWidget(button(tr("Save as scenario…"), "flat", "file", self.scenario_save_requested.emit))
        srow.addWidget(button(tr("Import…"), "flat", "folder", self.scenario_import_requested.emit,
                              tr("Add a scenario file to your scenarios")))
        sc.add(srow)
        self.sc_text = label("", "muted", wrap=True)
        sc.add(self.sc_text)
        lay.addWidget(sc)
        # kind of project
        m = Card(tr("Kind of project"), tr("Changes the outputs and how the photos are matched and scaled."))
        mrow = QHBoxLayout()
        mrow.setSpacing(10)
        self.m_group = QButtonGroup(self)
        self.m_buttons: dict[str, ChoiceButton] = {}
        for key, title, summary in presets.MODES:
            b = ChoiceButton(tr(title), tr(summary))
            b.clicked.connect(lambda _=False, k=key: self.mode_chosen.emit(k))
            self.m_group.addButton(b)
            self.m_buttons[key] = b
            mrow.addWidget(b)
        m.add(mrow)
        lay.addWidget(m)
        # quality
        q = Card(tr("Quality"), tr("How much detail to compute. Higher quality takes longer and needs more memory."))
        self.q_chip = Chip("")
        q.header.addWidget(self.q_chip)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.q_group = QButtonGroup(self)
        self.q_group.setExclusive(True)
        self.q_buttons: dict[str, ChoiceButton] = {}
        for key in presets.PRESET_ORDER:
            p = presets.PRESETS[key]
            b = ChoiceButton(tr(p.title), tr(p.summary))
            b.clicked.connect(lambda _=False, k=key: self.preset_chosen.emit(k))
            self.q_group.addButton(b)
            self.q_buttons[key] = b
            row.addWidget(b)
        q.add(row)
        lay.addWidget(q)
        # outputs
        o = Card(tr("Outputs"), tr("Turn off what you don't need; processing gets faster."))
        og = QGridLayout()
        og.setHorizontalSpacing(24)
        og.setVerticalSpacing(10)
        self.switches: dict[str, Switch] = {}
        for i, (sec, title) in enumerate(presets.OUTPUTS):
            s = Switch(tr(title))
            s.toggled.connect(lambda on, k=sec: self.output_toggled.emit(k, on))
            self.switches[sec] = s
            og.addWidget(s, i // 3, i % 3)
        o.add(og)
        lay.addWidget(o)
        # CRS and control
        cc = Card(tr("Coordinates and ground control"))
        form = QGridLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        form.addWidget(label(tr("Output coordinate system")), 0, 0)
        self.crs = CrsPicker(title=tr("Output coordinate system"))
        self.crs.picked.connect(lambda v: self.edited.emit("crs.target", v))
        form.addWidget(self.crs, 0, 1)
        self.crs_hint = label("", "muted", wrap=True)
        form.addWidget(self.crs_hint, 1, 1)
        form.addWidget(label(tr("Control points file")), 2, 0)
        self.gcp = PathRow(tr("CSV or TXT: name, X, Y, Z (optional)"), tr("Point files (*.csv *.txt);;All files (*)"))
        self.gcp.edited.connect(lambda v: self.edited.emit("control.file", v))
        form.addWidget(self.gcp, 2, 1)
        self.gcp_crs_label = label(tr("System of the control points"))
        form.addWidget(self.gcp_crs_label, 3, 0)
        self.gcp_crs = CrsPicker(none_text=tr("Same as the output system"),
                                 title=tr("System of the control points"))
        self.gcp_crs.picked.connect(lambda v: self.edited.emit("control.crs", v))
        form.addWidget(self.gcp_crs, 3, 1)
        form.addWidget(label(tr("Marks on the photos")), 4, 0)
        self.obs = PathRow(tr("CSV: point, photo, column, row (optional)"),
                           tr("Point files (*.csv *.txt);;All files (*)"))
        self.obs.edited.connect(lambda v: self.edited.emit("control.observations", v))
        form.addWidget(self.obs, 4, 1)
        form.setColumnStretch(1, 1)
        cc.add(form)
        lay.addWidget(cc)
        # camera positions
        pc = Card(tr("Camera positions"), tr("Precise RTK/PPK positions with their accuracies steady the model "
                                             "and can replace most control points."))
        pf = QGridLayout()
        pf.setHorizontalSpacing(14)
        pf.setVerticalSpacing(10)
        pf.addWidget(label(tr("Positions")), 0, 0)
        self.pos_source = QComboBox()
        for key, text in POSITION_SOURCES:
            self.pos_source.addItem(tr(text), key)
        self.pos_source.activated.connect(
            lambda i: self.edited.emit("positions.source", self.pos_source.itemData(i)))
        pf.addWidget(self.pos_source, 0, 1)
        self.pos_file_label = label(tr("Positions file"))
        pf.addWidget(self.pos_file_label, 1, 0)
        self.pos_file = PathRow(tr("CSV or TXT: photo, position, accuracy; or a trajectory with times"),
                                tr("Position files (*.csv *.txt *.pos);;All files (*)"))
        self.pos_file.edited.connect(lambda v: self.edited.emit("positions.file", v))
        pf.addWidget(self.pos_file, 1, 1)
        self.pos_crs_label = label(tr("System of the positions"))
        pf.addWidget(self.pos_crs_label, 2, 0)
        self.pos_crs = CrsPicker(title=tr("System of the positions"))
        self.pos_crs.picked.connect(lambda v: self.edited.emit("positions.crs", v or GEOGRAPHIC_3D))
        pf.addWidget(self.pos_crs, 2, 1)
        # raw GNSS data of the aircraft (positions.source = "gnss")
        self.gnss_obs_label = label(tr("Receiver observations"))
        pf.addWidget(self.gnss_obs_label, 3, 0)
        self.gnss_obs = PathRow(tr("RINEX observation file of the aircraft's GNSS receiver"),
                                tr("RINEX observations (*.obs *.??o *.rnx *.crx *.??d);;All files (*)"))
        self.gnss_obs.edited.connect(lambda v: self.edited.emit("gnss.rover_obs", v))
        pf.addWidget(self.gnss_obs, 3, 1)
        self.gnss_nav_label = label(tr("Navigation file"))
        pf.addWidget(self.gnss_nav_label, 4, 0)
        self.gnss_nav = PathRow(tr("RINEX navigation file (optional; downloaded when empty)"),
                                tr("RINEX navigation (*.nav *.??n *.??p *.??g *.rnx);;All files (*)"))
        self.gnss_nav.edited.connect(lambda v: self.edited.emit("gnss.nav", [v] if v else []))
        pf.addWidget(self.gnss_nav, 4, 1)
        self.gnss_mrk_label = label(tr("Photo times"))
        pf.addWidget(self.gnss_mrk_label, 5, 0)
        self.gnss_mrk = PathRow(tr("Exposure file of the flight, e.g. DJI *_Timestamp.MRK"),
                                tr("Exposure files (*.MRK *.mrk);;All files (*)"))
        self.gnss_mrk.edited.connect(lambda v: self.edited.emit("gnss.events", [v] if v else []))
        pf.addWidget(self.gnss_mrk, 5, 1)
        self.gnss_hint = label(tr("Topolux computes the antenna track with PRIDE PPP-AR (precise point positioning, "
                                  "no base station needed) and installs it the first time."), "muted", wrap=True)
        pf.addWidget(self.gnss_hint, 6, 1)
        self.lever_label = label(tr("Antenna offset (m)"))
        pf.addWidget(self.lever_label, 7, 0)
        self.lever = QLineEdit()
        self.lever.setPlaceholderText(tr("x, y, z from the camera to the antenna; empty when the positions "
                                         "refer to the camera"))
        self.lever.editingFinished.connect(self._lever_typed)
        pf.addWidget(self.lever, 7, 1)
        self.lever_hint = label(tr("In the camera frame: x to the right of the image, y down the image, z along "
                                   "the view. DJI RTK photos need no offset."), "muted", wrap=True)
        pf.addWidget(self.lever_hint, 8, 1)
        sw = QHBoxLayout()
        self.est_time = Switch(tr("Find the timing offset"))
        self.est_time.toggled.connect(lambda on: self.edited.emit("positions.estimate_time_offset", on))
        sw.addWidget(self.est_time)
        self.est_lever = Switch(tr("Find the antenna offset"))
        self.est_lever.toggled.connect(lambda on: self.edited.emit("positions.estimate_lever_arm", on))
        sw.addWidget(self.est_lever)
        sw.addStretch(1)
        pf.addLayout(sw, 9, 1)
        pf.setColumnStretch(1, 1)
        pc.add(pf)
        lay.addWidget(pc)
        lay.addStretch(1)

    def _lever_typed(self):
        try:
            v = parse_lever_arm(self.lever.text())
        except ValueError as exc:
            self.notes.setText(str(exc))
            self.notes.show()
            return
        self.edited.emit("positions.lever_arm", v)

    def _fill_positions(self, cfg: Config, lat, lon):
        pos = cfg.positions
        self.pos_source.setCurrentIndex(max(0, self.pos_source.findData(pos.source)))
        is_file = pos.source == "file"
        for w in (self.pos_file, self.pos_file_label, self.pos_crs, self.pos_crs_label):
            w.setVisible(is_file)
        self.pos_file.set(pos.file, cfg.base_dir)
        is_gnss = pos.source == "gnss"
        for w in (self.gnss_obs, self.gnss_obs_label, self.gnss_nav, self.gnss_nav_label, self.gnss_mrk,
                  self.gnss_mrk_label, self.gnss_hint):
            w.setVisible(is_gnss)
        g = cfg.gnss
        self.gnss_obs.set(g.rover_obs, cfg.base_dir)
        self.gnss_nav.set(g.nav[0] if g.nav else None, cfg.base_dir)
        self.gnss_mrk.set(g.events[0] if g.events else None, cfg.base_dir)
        items = [(GEOGRAPHIC_3D, tr("Latitude, longitude, ellipsoidal height (WGS 84)"))]
        items += [(c, crs_describe(c)) for c, _ in crs_items(lat, lon) if c and c != GEOGRAPHIC_3D]
        self.pos_crs.fill(items, pos.crs, lat, lon)
        used = pos.source != "none"
        for w in (self.lever, self.lever_label, self.lever_hint, self.est_time, self.est_lever):
            w.setVisible(used)
        if not self.lever.hasFocus():
            self.lever.setText(lever_arm_text(pos.lever_arm))
        for w, on in ((self.est_time, pos.estimate_time_offset), (self.est_lever, pos.estimate_lever_arm)):
            w.blockSignals(True)
            w.setChecked(on)
            w.blockSignals(False)

    def fill_scenarios(self, current: str = ""):
        """List the built-in and the user's scenarios; ``current`` is the project's."""
        self.sc_combo.blockSignals(True)
        self.sc_combo.clear()
        self.sc_combo.addItem(tr("None"), "")
        self._scenarios = {sc.key: sc for sc in SC.all_scenarios()}
        for sc in self._scenarios.values():
            self.sc_combo.addItem(tr(sc.title) if sc.builtin else sc.title, sc.key)
        if current and current not in self._scenarios:
            self.sc_combo.addItem(tr("{s} (not found)", s=current), current)
        i = self.sc_combo.findData(current)
        self.sc_combo.setCurrentIndex(max(i, 0))
        self.sc_combo.blockSignals(False)

    def _show_scenario(self, cfg: Config):
        key = cfg.project.scenario
        if getattr(self, "_scenarios", None) is None or self.sc_combo.findData(key) < 0:
            self.fill_scenarios(key)
        else:
            self.sc_combo.blockSignals(True)
            self.sc_combo.setCurrentIndex(self.sc_combo.findData(key))
            self.sc_combo.blockSignals(False)
        sc = self._scenarios.get(key)
        changed = []
        if sc is not None:
            try:
                changed = SC.changes(cfg, sc)
            except ValueError:
                changed = []
        self.sc_chip.set(tr("{n} settings changed", n=len(changed)) if changed else "", "chip-muted")
        self.sc_chip.setVisible(bool(changed))
        self.sc_again.setVisible(bool(changed))
        if sc is None:
            self.sc_text.setText(tr("This scenario is not on this computer.") if key else "")
        else:
            lines = [tr(sc.summary) if sc.builtin else sc.summary]
            lines += ["• " + (tr(h) if sc.builtin else h) for h in sc.hints]
            self.sc_text.setText("\n".join(x for x in lines if x))

    def set_config(self, cfg: Config, survey: scan.SurveyScan | None):
        self.name.setText(cfg.project.name)
        self.where.setText(str(cfg.base_dir))
        self._show_scenario(cfg)
        for k, b in self.m_buttons.items():
            b.setChecked(k == cfg.project.mode)
        cur = presets.current_preset(cfg)
        for k, b in self.q_buttons.items():
            b.setChecked(k == cur)
        if cur == "custom":
            self.q_group.setExclusive(False)
            for b in self.q_buttons.values():
                b.setChecked(False)
            self.q_group.setExclusive(True)
        self.q_chip.set(tr("Custom settings") if cur == "custom" else "", "chip-muted")
        self.q_chip.setVisible(cur == "custom")
        on = presets.outputs_enabled(cfg)
        for k, s in self.switches.items():
            s.blockSignals(True)
            s.setChecked(on.get(k, False))
            s.blockSignals(False)
        lat = survey.lat if survey else None
        lon = survey.lon if survey else None
        self.crs.fill(crs_items(lat, lon, cfg.crs.target), cfg.crs.target, lat, lon)
        guess = getattr(survey, "control_crs", None) if cfg.control.file else None
        gitems = [(None, "")] + ([(guess, crs_describe(guess))] if guess else [])
        gitems += [(c, crs_describe(c)) for c, _ in crs_items(lat, lon) if c]
        self.gcp_crs.fill(gitems, cfg.control.crs, lat, lon)
        for w in (self.gcp_crs, self.gcp_crs_label):
            w.setVisible(bool(cfg.control.file))
        name = scan.crs_name(cfg.crs.target) if cfg.crs.target else None
        self.c_crs.set(cfg.crs.target or tr("Automatic"),
                       name or (tr("UTM zone of the area") if not cfg.crs.target else ""))
        self.crs_hint.setText(tr("Suggested for this area: {n}", n=crs_items(lat, lon)[0][1])
                              if lat is not None else "")
        self.folders.set_config(cfg)
        self.gcp.set(cfg.control.file, cfg.base_dir)
        self.obs.set(cfg.control.observations, cfg.base_dir)
        self._fill_positions(cfg, lat, lon)
        self._fill_survey(cfg, survey)

    def _fill_survey(self, cfg: Config, s: scan.SurveyScan | None):
        if s is None:
            self.c_photos.set("…", tr("Reading the photos"))
            self.c_pos.set("…", "")
        elif not s.count and s.videos:
            self.c_photos.set(tr("{n} videos", n=len(s.videos)) if len(s.videos) > 1 else tr("1 video"),
                              tr("Key frames become the photos when the project runs"))
            self.c_pos.set("–", "")
        elif not s.count:
            self.c_photos.set("0", tr("No photos in {f}", f=Path(cfg.project.images).name), "error")
            self.c_pos.set("–", "")
        else:
            mp = f"  ·  {s.megapixels:.0f} MP" if s.megapixels else ""
            if s.videos:
                mp += "  ·  " + (tr("{n} videos", n=len(s.videos)) if len(s.videos) > 1 else tr("1 video"))
            self.c_photos.set(number(s.count), tr(s.camera or "Unknown camera") + mp)
            src = cfg.positions.source
            if src == "exif":
                if s.with_gps:
                    rtk = tr("{n} RTK fixed", n=s.rtk_fixed) if s.rtk_fixed else tr("from the photos (GPS)")
                    self.c_pos.set(f"{s.with_gps} / {s.count}", rtk, "ok" if s.with_gps == s.count else "warn")
                else:
                    self.c_pos.set(tr("None"), tr("Photos have no GPS; use control points"), "warn")
            else:
                self.c_pos.set({"file": tr("From a file"), "gnss": tr("GNSS processing"),
                                "none": tr("Not used")}.get(src, src), "")
        if cfg.control.file:
            n_gcp = getattr(s, "n_gcp", None)
            if n_gcp is None:
                self.c_gcp.set(tr("File set"), Path(cfg.control.file).name)
            else:
                self.c_gcp.set(str(n_gcp + s.n_cp), tr("{g} control, {c} check  ·  {f}", g=n_gcp, c=s.n_cp,
                                                       f=Path(cfg.control.file).name))
        else:
            self.c_gcp.set(tr("None"), tr("Optional; improves absolute accuracy"), "muted")
        warns = s.messages() if s else []
        used = cfg.control.crs or cfg.crs.target
        guess = getattr(s, "control_crs", None) if cfg.control.file else None
        if guess and used and guess != used:
            warns.append(tr("The control points look like {g}, but they are read as {u}. Pick their system under "
                            "System of the control points.", g=guess, u=used))
        self.notes.setVisible(bool(warns))
        self.notes.setText("\n".join("• " + w for w in warns))


class AdvancedView(QWidget):
    """All options (searchable) and the project file."""

    back = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 18, 28, 18)
        lay.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(button(tr("Back"), "flat", "back", self.back.emit))
        head.addWidget(label(tr("All settings"), "title"))
        head.addStretch(1)
        lay.addLayout(head)
        self.tabs = QTabWidget()
        self.settings = SettingsPanel()
        self.tabs.addTab(self.settings, tr("Options"))
        tf = QWidget()
        tl = QVBoxLayout(tf)
        tl.setContentsMargins(0, 8, 0, 0)
        tl.addWidget(label(tr("The project file as it will be saved. Edit it and press Apply."), "muted"))
        self.toml = QPlainTextEdit()
        self.toml.setFont(theme.mono_font(9.5))
        tl.addWidget(self.toml, 1)
        brow = QHBoxLayout()
        self.toml_status = label("", "muted")
        brow.addWidget(self.toml_status, 1)
        self.apply_btn = button(tr("Apply"), "primary")
        brow.addWidget(self.apply_btn)
        tl.addLayout(brow)
        self.tabs.addTab(tf, tr("Project file"))
        lay.addWidget(self.tabs, 1)


class ProjectPage(QStackedWidget):
    """``changed(Config)`` fires on every accepted edit, from either view."""

    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg: Config | None = None
        self.survey: scan.SurveyScan | None = None
        self._scan: Future | None = None
        self._scan_key = None
        self.overview = OverviewView()
        self.advanced = AdvancedView()
        self.addWidget(self.overview)
        self.addWidget(self.advanced)
        self.settings = self.advanced.settings
        self.toml = self.advanced.toml
        self.toml_status = self.advanced.toml_status
        self.overview.advanced_requested.connect(lambda: self.setCurrentIndex(1))
        self.overview.folder_btn.clicked.connect(self._open_folder)
        self.advanced.back.connect(lambda: self.setCurrentIndex(0))
        self.advanced.tabs.currentChanged.connect(self._tab_changed)
        self.advanced.apply_btn.clicked.connect(self.apply_toml)
        self.overview.edited.connect(self._edit)
        self.overview.preset_chosen.connect(self._preset)
        self.overview.mode_chosen.connect(self._mode)
        self.overview.output_toggled.connect(self._output)
        self.overview.scenario_chosen.connect(self.use_scenario)
        self.overview.scenario_save_requested.connect(self._ask_save_scenario)
        self.overview.scenario_import_requested.connect(self._ask_import_scenario)
        self.overview.check.exclude_changed.connect(lambda names: self._edit("project.exclude", names))
        self.settings.changed.connect(self._from_settings)
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._poll_scan)

    # -- data -------------------------------------------------------------------
    def set_config(self, cfg: Config, rescan: bool = False):
        self.cfg = cfg
        key = (str(cfg.base_dir / cfg.project.images), cfg.project.recursive, str(cfg.control.file),
               cfg.video.scan, tuple(map(str, cfg.video.files)), tuple(map(str, cfg.project.extra_images)),
               cfg.project.skip_copies)
        if rescan or key != self._scan_key:
            self._scan_key = key
            self.survey = None
            self._start_scan(cfg)
        self.settings.set_config(cfg)
        self.overview.set_config(cfg, self.survey)
        self.overview.check.request(cfg)
        if self.advanced.tabs.currentIndex() == 1:
            self._tab_changed(1)

    def _start_scan(self, cfg: Config):
        self._scan = _pool.submit(survey_project, cfg)
        self.timer.start()

    def _poll_scan(self):
        if self._scan is None or not self._scan.done():
            return
        self.timer.stop()
        try:
            self.survey = self._scan.result()
        except Exception:  # noqa: BLE001 - shown as an empty survey
            self.survey = scan.SurveyScan(folder=Path())
        self._scan = None
        if self.cfg is not None:
            self.overview.set_config(self.cfg, self.survey)

    def wait_scan(self, timeout: float = 30.0) -> bool:
        if self._scan is not None:
            self._scan.result(timeout)
            self._poll_scan()
        return self.survey is not None

    # -- edits ------------------------------------------------------------------
    def _apply(self, new: Config | None):
        if new is None:
            return
        self.cfg = new
        self.settings.set_config(new)
        self.overview.set_config(new, self.survey)
        self.overview.check.request(new)
        self.changed.emit(new)

    def _edit(self, key, value):
        try:
            new = F.with_value(self.cfg, key, value)
            if key == "positions.file" and value is not None and new.positions.source != "file":
                new = F.with_value(new, "positions.source", "file")  # a chosen file is meant to be used
            if key == "gnss.rover_obs" and value is not None and new.positions.source != "gnss":
                new = F.with_value(new, "positions.source", "gnss")
        except ValueError as exc:
            self.overview.notes.setText(str(exc))
            self.overview.notes.show()
            return
        if key.startswith("control."):
            self._scan_key = None  # count the points again
            self.set_config(new)
            self.changed.emit(new)
            return
        self._apply(new)

    def _preset(self, name):
        self._apply(presets.apply_preset(self.cfg, name))

    def _mode(self, mode):
        if self.cfg is not None and mode != self.cfg.project.mode:
            new = presets.with_mode(self.cfg, mode)
            self.set_config(new)  # rescans when the mode changes which videos are used
            self.changed.emit(new)

    def use_scenario(self, key: str):
        """Set the project up for a scenario (``""``: no scenario; the settings stay as they are)."""
        if self.cfg is None:
            return
        try:
            new = SC.apply(self.cfg, SC.find(key)) if key else F.with_value(self.cfg, "project.scenario", "")
        except (KeyError, ValueError) as exc:
            self.overview.set_config(self.cfg, self.survey)
            self.overview.notes.setText(str(exc).strip("'\""))
            self.overview.notes.show()
            return
        self.overview.notes.hide()
        self.set_config(new)
        self.changed.emit(new)

    def save_scenario(self, title: str, overwrite: bool = False) -> Path:
        """Save the project's settings as a user scenario and mark the project as following it."""
        sc = SC.from_config(self.cfg, title)
        path = SC.save(sc, overwrite=overwrite)
        new = F.with_value(self.cfg, "project.scenario", sc.key)
        self.overview.fill_scenarios(sc.key)
        self._apply(new)
        return path

    def import_scenario(self, path) -> SC.Scenario:
        sc = SC.import_file(path, overwrite=True)
        self.overview.fill_scenarios(self.cfg.project.scenario if self.cfg else "")
        return sc

    def _ask_save_scenario(self):
        if self.cfg is None:
            return
        title, ok = QInputDialog.getText(self, tr("Save as scenario…"), tr("Name of the scenario"))
        if not ok or not title.strip():
            return
        try:
            path = self.save_scenario(title)
        except FileExistsError:
            r = QMessageBox.question(self, "Topolux", tr("There is already a scenario called {s}. Replace it?",
                                                         s=title.strip()))
            if r != QMessageBox.Yes:
                return
            path = self.save_scenario(title, overwrite=True)
        except OSError as exc:
            QMessageBox.warning(self, "Topolux", tr("Could not save the scenario:\n{e}", e=exc))
            return
        self.overview.notes.setText(tr("Saved as a scenario in {f}", f=path.parent))
        self.overview.notes.show()

    def _ask_import_scenario(self):
        f, _ = QFileDialog.getOpenFileName(self, tr("Import…"), str(Path.home()),
                                           tr("Scenarios (*.toml);;All files (*)"))
        if not f:
            return
        try:
            sc = self.import_scenario(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Topolux", tr("Could not read the scenario:\n{e}", e=exc))
            return
        self.overview.notes.setText(tr("{s} was added to your scenarios.", s=sc.title))
        self.overview.notes.show()

    def _output(self, section, on):
        self._apply(presets.set_output(self.cfg, section, on))

    def _from_settings(self, cfg):
        self.cfg = cfg
        self.overview.set_config(cfg, self.survey)
        self.overview.check.request(cfg)
        self.changed.emit(cfg)

    def _open_folder(self):
        if self.cfg is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.cfg.base_dir)))

    # -- project file -----------------------------------------------------------
    def _tab_changed(self, i):
        if i == 1 and self.cfg is not None:
            self.toml.setPlainText(dump_config(self.cfg))
            self.toml.document().setModified(False)
            self.toml_status.clear()

    def apply_toml(self) -> bool:
        if self.cfg is None:
            return False
        try:
            cfg = F.config_from_toml(self.toml.toPlainText(), self.cfg.base_dir)
        except ValueError as exc:
            self.toml_status.setText(tr("Not applied: {e}", e=exc))
            self.toml_status.setProperty("role", "error")
            theme.repolish(self.toml_status)
            return False
        self.toml_status.setText(tr("Applied"))
        self.toml_status.setProperty("role", "ok")
        theme.repolish(self.toml_status)
        self.toml.document().setModified(False)
        self.set_config(cfg)
        self.changed.emit(cfg)
        return True

    def apply_toml_if_edited(self) -> bool:
        if self.toml.document().isModified():
            return self.apply_toml()
        return True

    def set_running(self, running: bool):
        self.overview.setEnabled(not running)
        self.settings.setEnabled(not running)
        self.advanced.apply_btn.setEnabled(not running)
