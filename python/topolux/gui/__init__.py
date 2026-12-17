"""Desktop interface (PySide6): ``topolux-gui [project.toml | photo folder]``.

Install with ``pip install "topolux[gui]"``, or use the installer from the
release page, which needs no Python. The GUI drives the same
:class:`topolux.Project` API as the command line, so a project made in one
runs in the other.
"""

from __future__ import annotations

import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--probe-gl"]:  # the graphics card check of the installed application (topolux.view.gl)
        from topolux.view.gl import _probe_main

        _probe_main(argv[1] if len(argv) > 1 else None)
        return 0
    try:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print('The desktop interface needs PySide6: pip install "topolux[gui]"', file=sys.stderr)
        return 2
    from pathlib import Path

    from topolux.gui import i18n, icons, theme

    app = QApplication.instance() or QApplication([sys.argv[0], *argv])
    app.setApplicationName("Topolux")
    app.setOrganizationName("Topolux")
    app.setApplicationDisplayName("Topolux")
    s = QSettings("Topolux", "topolux")
    i18n.set_language(s.value("language", "auto"))
    theme.apply(app, s.value("theme", "auto"))
    app.setWindowIcon(icons.app_icon())
    from topolux.gui.window import MainWindow

    args = [a for a in argv if not a.startswith("-")]
    target = Path(args[0]) if args else None
    win = MainWindow(target if target and (target.suffix == ".toml" or (target / "topolux.toml").exists())
                     else None)
    win.show()
    if "--self-test" in argv:  # used by the installer builds: open the window, then quit
        from PySide6.QtCore import QTimer

        QTimer.singleShot(1500, app.quit)
        code = app.exec()
        print("topolux-gui self-test ok")
        return code
    if target and target.is_dir() and not (target / "topolux.toml").exists():
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: win.new_project(str(target)))  # a photo folder: start the wizard on it
    return app.exec()


__all__ = ["main"]
