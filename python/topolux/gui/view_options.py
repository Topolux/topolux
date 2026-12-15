"""The settings of the 3D views: a small panel behind a button, remembered between sessions."""

from __future__ import annotations

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QMenu, QSpinBox, QWidget, QWidgetAction

from topolux.gui.i18n import tr
from topolux.view.options import ViewOptions

_KEY = "view/options"


def load() -> ViewOptions:
    raw = QSettings("Topolux", "topolux").value(_KEY, {})
    return ViewOptions.from_dict(raw if isinstance(raw, dict) else {})


def save(opts: ViewOptions) -> None:
    QSettings("Topolux", "topolux").setValue(_KEY, opts.to_dict())


class OptionsPanel(QWidget):
    """Renderer, detail, budgets and the rest; ``changed`` carries the new options (already saved)."""

    changed = Signal(object)

    def __init__(self, opts: ViewOptions, mesh: bool = False, parent=None):
        super().__init__(parent)
        self.opts = opts
        form = QFormLayout(self)
        form.setContentsMargins(12, 10, 12, 10)
        self.renderer = QComboBox()
        for key, text in (("auto", tr("Automatic (graphics card when it works)")), ("gpu", tr("Graphics card")),
                          ("cpu", tr("Processor"))):
            self.renderer.addItem(text, key)
        form.addRow(tr("Drawing"), self.renderer)
        self.detail = QComboBox()
        for key, text in (("fast", tr("Fast")), ("balanced", tr("Balanced")), ("fine", tr("Fine"))):
            self.detail.addItem(text, key)
        form.addRow(tr("Detail"), self.detail)
        self.lod = QCheckBox(tr("Coarser far away and while moving"))
        form.addRow(tr("Level of detail"), self.lod)
        self.budget = QSpinBox()
        self.budget.setRange(0, 200)
        self.budget.setSpecialValueText(tr("Automatic"))
        self.budget.setSuffix(" " + tr("million"))
        form.addRow(tr("Faces at most") if mesh else tr("Points at most"), self.budget)
        self.lighting = QComboBox()
        for key, text in (("auto", tr("Automatic (on with the graphics card)")), ("on", tr("On")),
                          ("off", tr("Off"))):
            self.lighting.addItem(text, key)
        form.addRow(tr("Shading") if mesh else tr("Depth shading"), self.lighting)
        self.round = QCheckBox(tr("Round points"))
        self.texture = QCheckBox(tr("Show the texture"))
        if mesh:
            form.addRow("", self.texture)
        else:
            form.addRow("", self.round)
        self.gpu_mem = QSpinBox()
        self.gpu_mem.setRange(128, 65536)
        self.gpu_mem.setSingleStep(256)
        self.gpu_mem.setSuffix(" MB")
        form.addRow(tr("Graphics memory"), self.gpu_mem)
        self.mesh = mesh
        self.set_options(opts)
        for w in (self.renderer, self.detail, self.lighting):
            w.currentIndexChanged.connect(self._edited)
        for w in (self.lod, self.round, self.texture):
            w.toggled.connect(self._edited)
        for w in (self.budget, self.gpu_mem):
            w.valueChanged.connect(self._edited)

    def set_options(self, opts: ViewOptions) -> None:
        self.opts = opts
        widgets = (self.renderer, self.detail, self.lighting, self.lod, self.round, self.texture, self.budget,
                   self.gpu_mem)
        for w in widgets:
            w.blockSignals(True)
        self.renderer.setCurrentIndex(max(0, self.renderer.findData(opts.renderer)))
        self.detail.setCurrentIndex(max(0, self.detail.findData(opts.detail)))
        self.lighting.setCurrentIndex(max(0, self.lighting.findData(opts.lighting)))
        self.lod.setChecked(opts.lod)
        self.round.setChecked(opts.round_points)
        self.texture.setChecked(opts.texture)
        self.budget.setValue(round((opts.mesh_faces if self.mesh else opts.point_budget) / 1e6))
        self.gpu_mem.setValue(opts.gpu_memory_mb)
        for w in widgets:
            w.blockSignals(False)

    def _edited(self, *_):
        o = self.opts
        o.renderer = self.renderer.currentData()
        o.detail = self.detail.currentData()
        o.lighting = self.lighting.currentData()
        o.lod = self.lod.isChecked()
        o.round_points = self.round.isChecked()
        o.texture = self.texture.isChecked()
        if self.mesh:
            o.mesh_faces = self.budget.value() * 1_000_000
        else:
            o.point_budget = self.budget.value() * 1_000_000
        o.gpu_memory_mb = self.gpu_mem.value()
        save(o)
        self.changed.emit(o)


def options_button(opts: ViewOptions, mesh: bool = False):
    """A "View settings" button that opens the panel below it; returns (button, panel)."""
    from topolux.gui.widgets import button

    btn = button(tr("View settings"), "flat", "sliders",
                 tip=tr("Drawing on the graphics card or the processor, detail, budget, shading"))
    menu = QMenu(btn)
    panel = OptionsPanel(opts, mesh)
    act = QWidgetAction(menu)
    act.setDefaultWidget(panel)
    menu.addAction(act)
    btn.setMenu(menu)
    return btn, panel
