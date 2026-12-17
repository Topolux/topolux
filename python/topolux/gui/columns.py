"""Column picker for a points file whose header Topolux cannot read: shows the first rows and lets the
user say which column holds the point name and each coordinate."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from topolux.gui.i18n import tr
from topolux.gui.widgets import button, label

# (field, text) in the order the menus show them; "" leaves a column out
CHOICES = (
    ("", "Not used"),
    ("name", "Point name"),
    ("x", "X / Easting"),
    ("y", "Y / Northing"),
    ("z", "Z / Height"),
    ("lat", "Latitude"),
    ("lon", "Longitude"),
    ("sx", "Accuracy X"),
    ("sy", "Accuracy Y"),
    ("sz", "Accuracy Z"),
    ("role", "Role (GCP, check point)"),
)


def problem(fields: list[str]) -> str | None:
    """Why ``fields`` cannot be used, or None."""
    used = [f for f in fields if f]
    dup = sorted({f for f in used if used.count(f) > 1})
    if dup:
        names = dict(CHOICES)
        return tr("Each choice can be used once: {c}", c=", ".join(tr(names[f]) for f in dup))
    if "z" not in used or not ({"x", "y"} <= set(used) or {"lat", "lon"} <= set(used)):
        return tr("Choose the columns of X, Y and Z (or latitude, longitude and height).")
    return None


class ColumnsDialog(QDialog):
    """Pick the field of each column of ``path``; :attr:`columns` holds the choice after it is accepted."""

    def __init__(self, parent=None, path=None, message: str | None = None):
        from topolux.io.control import guess_columns, preview

        super().__init__(parent)
        self.setWindowTitle(tr("Columns of the points file"))
        self.resize(820, 460)
        self.path = Path(path)
        rows = preview(self.path, 9)
        width = max((len(r) for r in rows), default=0)
        rows = [r + [""] * (width - len(r)) for r in rows]
        guess = guess_columns(rows[0]) if rows else []
        if not any(guess) and width >= 3:
            guess = ["name", "x", "y", "z"][:width] if width >= 4 else ["x", "y", "z"]
        guess = (guess + [""] * width)[:width]
        self.columns: list[str] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        lay.addWidget(label(tr("Which column holds what?"), "title"))
        lay.addWidget(label(message or tr("Topolux could not tell the columns of {f} apart from their names. "
                                          "Choose what each column holds; the first rows of the file are "
                                          "shown below.", f=self.path.name), "muted", wrap=True))
        self.table = QTableWidget(len(rows) + 1, width)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.boxes: list[QComboBox] = []
        for c in range(width):
            box = QComboBox()
            for f, t in CHOICES:
                box.addItem(tr(t), f)
            box.setCurrentIndex(max(0, [f for f, _ in CHOICES].index(guess[c]) if guess[c] in dict(CHOICES) else 0))
            box.currentIndexChanged.connect(lambda _=0: self._check())
            self.table.setCellWidget(0, c, box)
            self.boxes.append(box)
            for r, row in enumerate(rows, 1):
                it = QTableWidgetItem(row[c])
                it.setFlags(Qt.ItemIsEnabled)
                self.table.setItem(r, c, it)
        lay.addWidget(self.table, 1)
        lay.addWidget(label(tr("A first row with column names is skipped by itself."), "muted", wrap=True))
        self.note = label("", "muted", wrap=True)
        lay.addWidget(self.note)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(button(tr("Cancel"), "flat", None, self.reject))
        self.ok = button(tr("Use these columns"), "primary", None, self.accept)
        bottom.addWidget(self.ok)
        lay.addLayout(bottom)
        self._check()

    def fields(self) -> list[str]:
        return [b.currentData() or "" for b in self.boxes]

    def _check(self):
        why = problem(self.fields())
        self.note.setText(why or "")
        self.ok.setEnabled(why is None)

    def accept(self):
        if problem(self.fields()) is not None:
            return
        self.columns = self.fields()
        super().accept()


def ask_columns(parent, path, message: str | None = None) -> list[str] | None:
    """Open the column picker for ``path``; the chosen fields, or None when cancelled."""
    dlg = ColumnsDialog(parent, path, message)
    return dlg.columns if dlg.exec() else None
