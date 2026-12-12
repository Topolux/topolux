"""Settings form generated from the configuration model."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from topolux.core.config import Config
from topolux.gui import fields as F
from topolux.gui import theme
from topolux.gui.i18n import tr
from topolux.gui.widgets import Card, label

AUTO = "auto"


class FieldEditor(QWidget):
    """One editor widget for one config field; emits ``edited(key, value)``."""

    edited = Signal(str, object)

    def __init__(self, spec: F.FieldSpec, base_dir: Path, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.base_dir = base_dir
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._updating = False
        if spec.kind == "bool":
            self.w = QCheckBox()
            self.w.setProperty("switch", "false")
            self.w.toggled.connect(lambda v: self._emit(bool(v)))
        elif spec.kind in ("choice", "plugin"):
            self.w = QComboBox()
            self.w.setEditable(spec.kind == "plugin")
            self.w.addItems(F.plugin_choices(spec))
            self.w.setMinimumWidth(160)
            if spec.optional:
                self.w.insertItem(0, AUTO)
            self.w.currentTextChanged.connect(self._combo)
        else:
            self.w = QLineEdit()
            if spec.optional:
                self.w.setPlaceholderText(AUTO)
            self.w.editingFinished.connect(self._text)
        lay.addWidget(self.w, 1)
        if spec.kind == "path":
            b = QPushButton(tr("Browse…"))
            b.setProperty("kind", "flat")
            b.clicked.connect(self._browse)
            lay.addWidget(b)
        if spec.help:
            self.setToolTip(spec.help)
            self.w.setToolTip(spec.help)
        self.set_error(None)

    def _emit(self, value):
        if not self._updating:
            self.edited.emit(self.spec.key, value)

    def _combo(self, text: str):
        self._emit(None if (self.spec.optional and text == AUTO) else text)

    def _text(self):
        try:
            value = F.from_text(self.spec, self.w.text())
        except ValueError:
            self.set_error(f"not a valid {self.spec.kind}")
            return
        self._emit(value)

    def _browse(self):
        start = str(self.base_dir)
        if self.spec.folder:
            p = QFileDialog.getExistingDirectory(self, self.spec.label, start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, self.spec.label, start)
        if p:
            rel = F.relative_path(Path(p), self.base_dir)
            self.w.setText(rel.as_posix())
            self._emit(rel)

    def set_value(self, value):
        self._updating = True
        try:
            if self.spec.kind == "bool":
                self.w.setChecked(bool(value))
            elif isinstance(self.w, QComboBox):
                text = AUTO if value is None else F.to_text(self.spec, value)
                if self.w.findText(text) < 0:
                    self.w.addItem(text)
                self.w.setCurrentText(text)
            else:
                self.w.setText(F.to_text(self.spec, value))
        finally:
            self._updating = False

    def set_error(self, message: str | None):
        self.w.setProperty("error", "true" if message else "false")
        theme.repolish(self.w)
        if message:
            self.w.setToolTip(message)
        elif self.spec.help:
            self.w.setToolTip(self.spec.help)


class SettingsPanel(QWidget):
    """Every option, generated from the configuration model.

    A search box filters the options by name, section or help text; the
    list on the left jumps to a section. Edits are validated at once and
    ``changed(Config)`` carries the new config.
    """

    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg: Config | None = None
        self.editors: dict[str, list[FieldEditor]] = {}
        self.sections: dict[str, tuple[QWidget, list]] = {}
        self.specs = F.field_specs()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("Search options, e.g. resolution, GPU, GCP"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        outer.addWidget(self.search)
        body = QHBoxLayout()
        body.setSpacing(12)
        self.nav = QListWidget()
        self.nav.setProperty("kind", "sections")
        self.nav.setFixedWidth(190)
        self.nav.currentRowChanged.connect(self._jump)
        body.addWidget(self.nav)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.inner = QWidget()
        self.form_lay = QVBoxLayout(self.inner)
        self.form_lay.setContentsMargins(0, 0, 8, 0)
        self.form_lay.setSpacing(12)
        self.scroll.setWidget(self.inner)
        body.addWidget(self.scroll, 1)
        outer.addLayout(body, 1)
        self.message = label("", "error", wrap=True)
        outer.addWidget(self.message)
        self.empty = label(tr("No option matches the search."), "muted")
        self.empty.hide()
        self.form_lay.addWidget(self.empty)

    def _section(self, sec: str, specs: list[F.FieldSpec], base: Path):
        card = Card(tr(F.SECTION_TITLES.get(sec, sec)))
        grid = QFormLayout()
        grid.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)
        grid.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        card.add(grid)
        rows = []
        for spec in specs:
            if spec.kind == "other":
                continue  # edited in the project file tab
            ed = FieldEditor(spec, base)
            ed.edited.connect(self._edited)
            self.editors.setdefault(spec.key, []).append(ed)
            lab = QLabel(tr(spec.label))
            lab.setToolTip(spec.help)
            lab.setMinimumWidth(200)
            grid.addRow(lab, ed)
            text = " ".join([sec, spec.name, spec.label, tr(spec.label), spec.help,
                             F.SECTION_TITLES.get(sec, ""), tr(F.SECTION_TITLES.get(sec, ""))]).lower()
            rows.append((lab, ed, text))
        if not rows:
            card.deleteLater()
            return
        self.form_lay.addWidget(card)
        self.sections[sec] = (card, rows)
        it = QListWidgetItem(tr(F.SECTION_TITLES.get(sec, sec)))
        it.setData(Qt.UserRole, sec)
        self.nav.addItem(it)

    def set_config(self, cfg: Config):
        first = self.cfg is None or not self.editors
        self.cfg = cfg
        if first:
            for sec, specs in self.specs.items():
                self._section(sec, specs, cfg.base_dir)
            self.form_lay.addStretch(1)
        for eds in self.editors.values():
            for ed in eds:
                ed.base_dir = cfg.base_dir
                ed.set_value(F.get_value(cfg, ed.spec))
                ed.set_error(None)
        self.message.clear()

    def _jump(self, row: int):
        it = self.nav.item(row)
        if it is None or self.search.text():
            return
        card = self.sections[it.data(Qt.UserRole)][0]
        self.scroll.verticalScrollBar().setValue(card.y())

    def _filter(self, text: str):
        words = text.lower().split()
        shown_any = False
        for sec, (card, rows) in self.sections.items():
            n = 0
            for lab, ed, hay in rows:
                ok = all(w in hay for w in words)
                lab.setVisible(ok)
                ed.setVisible(ok)
                n += ok
            card.setVisible(n > 0)
            shown_any |= n > 0
            for i in range(self.nav.count()):
                if self.nav.item(i).data(Qt.UserRole) == sec:
                    self.nav.item(i).setHidden(n == 0)
        self.empty.setVisible(not shown_any)

    def _edited(self, key: str, value):
        try:
            new = F.with_value(self.cfg, key, value)
        except ValueError as exc:
            for ed in self.editors[key]:
                ed.set_error(str(exc))
            self.message.setText(str(exc))
            return
        self.message.clear()
        self.cfg = new
        for ed in self.editors[key]:
            ed.set_error(None)
            ed.set_value(F.get_value(new, ed.spec))
        self.changed.emit(new)
