"""Desktop interface (PySide6): ``topolux-gui [project.toml]``.

Install with ``pip install "topolux[gui]"``. The GUI drives the same
:class:`topolux.Project` API as the command line, so a project made in one
runs in the other.
"""

from __future__ import annotations

import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print('The desktop interface needs PySide6: pip install "topolux[gui]"', file=sys.stderr)
        return 2
    from topolux.gui.window import MainWindow

    app = QApplication.instance() or QApplication([sys.argv[0], *argv])
    app.setApplicationName("Topolux")
    app.setOrganizationName("Topolux")
    win = MainWindow(argv[0] if argv and not argv[0].startswith("-") else None)
    win.show()
    return app.exec()


__all__ = ["main"]
