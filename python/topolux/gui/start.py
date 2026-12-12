"""Start page: new project, open, try the sample, and the recent projects."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from topolux.gui import icons, theme
from topolux.gui.i18n import tr
from topolux.gui.widgets import ClickFrame, button, label

MAX_RECENT = 12


def recent_projects() -> list[Path]:
    v = QSettings("Topolux", "topolux").value("recent", [])
    if isinstance(v, str):
        v = [v]
    out = []
    for s in v or []:
        p = Path(s)
        if p.exists() and p not in out:
            out.append(p)
    return out


def remember_project(path: Path) -> None:
    path = Path(path).resolve()
    items = [p for p in recent_projects() if p.resolve() != path]
    items.insert(0, path)
    s = QSettings("Topolux", "topolux")
    s.setValue("recent", [str(p) for p in items[:MAX_RECENT]])
    s.setValue("last_project", str(path))


def forget_project(path: Path) -> None:
    items = [p for p in recent_projects() if p.resolve() != Path(path).resolve()]
    QSettings("Topolux", "topolux").setValue("recent", [str(p) for p in items])


def _project_info(path: Path) -> tuple[str, Path | None, float]:
    """Name, a preview picture and the last change time of a project file, read without loading the config."""
    name, workdir = path.parent.name, path.parent / "topolux_out"
    try:
        import tomllib

        d = tomllib.loads(path.read_text(encoding="utf-8"))
        pr = d.get("project", {})
        name = pr.get("name") or name
        wd = Path(pr.get("workdir", "topolux_out"))
        workdir = wd if wd.is_absolute() else path.parent / wd
    except Exception:  # noqa: BLE001 - a broken file still shows in the list
        pass
    thumb = None
    for rel in ("ortho/orthomosaic_preview.png", "dsm/dsm_preview.png"):
        if (workdir / rel).exists():
            thumb = workdir / rel
            break
    changed = path.stat().st_mtime
    rep = workdir / "report" / "report.json"
    if rep.exists():
        changed = max(changed, rep.stat().st_mtime)
    return name, thumb, changed


def _ago(t: float) -> str:
    d = time.time() - t
    if d < 90:
        return tr("just now")
    if d < 3600:
        return tr("{n} min ago", n=int(d // 60))
    if d < 86400:
        return tr("{n} h ago", n=int(d // 3600))
    if d < 86400 * 30:
        return tr("{n} days ago", n=int(d // 86400))
    return time.strftime("%Y-%m-%d", time.localtime(t))


class ActionTile(ClickFrame):
    def __init__(self, icon: str, title: str, text: str, primary: bool = False):
        super().__init__()
        self.setProperty("card", "tile-primary" if primary else "tile")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(118)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(6)
        c = theme.colors()
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon, c.on_accent if primary else c.accent, 26))
        lay.addWidget(ic)
        t = label(title, "h2")
        d = label(text, "muted", wrap=True)
        if primary:
            t.setProperty("on", "accent")
            d.setProperty("on", "accent")
        lay.addWidget(t)
        lay.addWidget(d)
        lay.addStretch(1)


class RecentCard(ClickFrame):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.setProperty("card", "row")
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(str(path))
        name, thumb, changed = _project_info(path)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 14, 10)
        lay.setSpacing(12)
        pic = QLabel()
        pic.setFixedSize(QSize(96, 68))
        pic.setAlignment(Qt.AlignCenter)
        pic.setProperty("role", "thumb")
        pm = QPixmap(str(thumb)) if thumb else QPixmap()
        if not pm.isNull():
            pic.setPixmap(pm.scaled(pic.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                         .copy(0, 0, 96, 68))
        else:
            pic.setPixmap(icons.pixmap("project", theme.colors().muted, 28))
        lay.addWidget(pic)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(name, "h2"))
        p = label(str(path.parent), "caption")
        p.setMaximumWidth(420)
        col.addWidget(p)
        col.addWidget(label(tr("Changed {t}", t=_ago(changed)) + ("" if thumb else "  ·  " + tr("not processed yet")),
                            "muted"))
        col.addStretch(1)
        lay.addLayout(col, 1)


class StartPage(QWidget):
    new_requested = Signal()
    open_requested = Signal()
    sample_requested = Signal()
    project_chosen = Signal(str)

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
        lay.setContentsMargins(48, 40, 48, 32)
        lay.setSpacing(18)
        hero = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(64, 64))
        hero.addWidget(logo)
        hero.addSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label("Topolux", "display"))
        col.addWidget(label(tr("Photos to maps, surface models and 3D models, on your own computer."), "muted"))
        hero.addLayout(col, 1)
        lay.addLayout(hero)
        lay.addSpacing(6)
        tiles = QGridLayout()
        tiles.setSpacing(14)
        t1 = ActionTile("folder-plus", tr("New project"), tr("Pick a folder of photos. Topolux reads the camera, "
                                                             "GPS and coordinate system for you."), primary=True)
        t2 = ActionTile("folder", tr("Open project"), tr("Open a topolux.toml made here or on the command line."))
        t3 = ActionTile("sample", tr("Try the sample"), tr("A small made-up drone survey with control points, "
                                                           "ready in under a minute."))
        t1.clicked.connect(self.new_requested)
        t2.clicked.connect(self.open_requested)
        t3.clicked.connect(self.sample_requested)
        for i, t in enumerate((t1, t2, t3)):
            tiles.addWidget(t, 0, i)
        lay.addLayout(tiles)
        lay.addSpacing(8)
        rh = QHBoxLayout()
        rh.addWidget(label(tr("Recent projects"), "title"))
        rh.addStretch(1)
        lay.addLayout(rh)
        self.recent_box = QVBoxLayout()
        self.recent_box.setSpacing(8)
        lay.addLayout(self.recent_box)
        self.no_recent = label(tr("Projects you open or create show here."), "muted")
        lay.addWidget(self.no_recent)
        lay.addStretch(1)
        foot = QHBoxLayout()
        self.version = label("", "caption")
        foot.addWidget(self.version)
        foot.addStretch(1)
        foot.addWidget(button(tr("Documentation"), "link", "help",
                              lambda: self._url("https://github.com/Topolux/topolux#readme")))
        lay.addLayout(foot)
        self.refresh()

    @staticmethod
    def _url(u):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(u))

    def refresh(self):
        import topolux

        self.version.setText(f"Topolux {topolux.__version__}")
        while self.recent_box.count():
            w = self.recent_box.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        items = recent_projects()
        self.no_recent.setVisible(not items)
        for p in items[:8]:
            card = RecentCard(p)
            card.clicked.connect(lambda p=p: self.project_chosen.emit(str(p)))
            self.recent_box.addWidget(card)
