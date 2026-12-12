"""Settings form generated from the configuration model."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolBox,
    QVBoxLayout,
    QWidget,
)

from topolux.core.config import Config
from topolux.gui import fields as F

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
            self.w.toggled.connect(lambda v: self._emit(bool(v)))
        elif spec.kind in ("choice", "plugin"):
            self.w = QComboBox()
            self.w.setEditable(spec.kind == "plugin")
            self.w.addItems(F.plugin_choices(spec))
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
            b = QPushButton("…")
            b.setFixedWidth(28)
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
        self.w.setStyleSheet("" if not message else "border: 1px solid #d33;")
        if message:
            self.w.setToolTip(message)
        elif self.spec.help:
            self.w.setToolTip(self.spec.help)


class SettingsPanel(QWidget):
    """All options, grouped like the project file; a "Basic" page comes first.

    Edits are validated at once; ``changed(Config)`` carries the new config.
    """

    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg: Config | None = None
        self.editors: dict[str, list[FieldEditor]] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.box = QToolBox()
        lay.addWidget(self.box)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #c33;")
        lay.addWidget(self.message)
        self.specs = F.field_specs()

    def _page(self, title: str, specs: list[F.FieldSpec], base: Path, labels: dict | None = None):
        page = QWidget()
        form = QFormLayout(page)
        for spec in specs:
            if spec.kind == "other":
                continue  # edited in the project file tab
            ed = FieldEditor(spec, base)
            ed.edited.connect(self._edited)
            self.editors.setdefault(spec.key, []).append(ed)
            label = QLabel((labels or {}).get((spec.section, spec.name), spec.label))
            label.setToolTip(spec.help)
            form.addRow(label, ed)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.box.addItem(scroll, title)

    def set_config(self, cfg: Config):
        first = self.cfg is None or not self.editors
        self.cfg = cfg
        if first:
            base = cfg.base_dir
            by_key = {s.key: s for specs in self.specs.values() for s in specs}
            self._page("Basic", [by_key[f"{a}.{b}"] for a, b in F.BASIC], base, F.BASIC_LABELS)
            for sec, specs in self.specs.items():
                self._page(F.SECTION_TITLES.get(sec, sec), specs, base)
        for eds in self.editors.values():
            for ed in eds:
                ed.base_dir = cfg.base_dir
                ed.set_value(F.get_value(cfg, ed.spec))
                ed.set_error(None)
        self.message.clear()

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
