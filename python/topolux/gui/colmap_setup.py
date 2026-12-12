"""COLMAP setup from the desktop interface.

On the first start on Windows the window checks for COLMAP. When none is
installed and the computer has an NVIDIA GPU (or pycolmap is missing), it
offers to download the official COLMAP build and shows a progress bar.
The toolbar's COLMAP button shows what is in use and can download it again.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QProgressDialog

from topolux.sfm import install, locate


def _gpu() -> bool:
    from topolux.sfm.colmap import nvidia_gpu_count

    return nvidia_gpu_count() > 0


def _configured(win) -> str:
    try:
        return win.project.config.sfm.colmap if win.project is not None else "colmap"
    except AttributeError:
        return "colmap"


def downloading(win) -> bool:
    t = getattr(win, "_colmap_thread", None)
    return t is not None and t.is_alive()


def check_on_start(win) -> None:
    """Offer the COLMAP download when this computer needs it and has none."""
    if not install.can_download() or locate.find_colmap(_configured(win)) is not None:
        return
    gpu = _gpu()
    if not gpu and locate.pycolmap_version():
        return  # pycolmap covers SfM on the CPU; nothing to download
    if gpu:
        text = ("COLMAP is not installed yet.\n\nThis computer has an NVIDIA GPU. Topolux can download the official "
                "COLMAP build with CUDA (about 450 MB) for fast matching and dense point clouds.\n\nDownload it now? "
                "If you choose No, Topolux downloads it when a run first needs it.")
    else:
        text = ("COLMAP is not installed yet, and SfM needs it.\n\nDownload the official COLMAP build now "
                "(about 100 MB)?")
    if QMessageBox.question(win, "Topolux", text, QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
        start_download(win, cuda=None)


def manage(win) -> None:
    """Toolbar button: show which COLMAP is used and offer to download the official build."""
    if downloading(win):
        return
    loc = locate.find_colmap(_configured(win))
    pyc = locate.pycolmap_version()
    if loc is not None:
        now = f"COLMAP in use:\n{loc.path}\n({loc.describe()})"
    elif pyc:
        now = f"No COLMAP program found. SfM runs through pycolmap {pyc} on the CPU; dense matching is off."
    else:
        now = "No COLMAP found, and pycolmap is not installed. SfM cannot run."
    if not install.can_download():
        QMessageBox.information(win, "COLMAP", f"{now}\n\nFor the full COLMAP, {install.manual_hint()}.")
        return
    build = "with CUDA" if _gpu() else "without CUDA"
    ask = f"{now}\n\nDownload the official COLMAP build ({build}) now?"
    if QMessageBox.question(win, "COLMAP", ask, QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
        start_download(win, cuda=None, force=loc is not None and loc.source == "topolux")


def start_download(win, cuda: bool | None = None, force: bool = False) -> None:
    """Download COLMAP in a background thread with a progress dialog."""
    if downloading(win):
        return
    state: dict = {"done": 0, "total": None, "record": None, "error": None, "cancel": False}

    def progress(done, total):
        if state["cancel"]:
            raise install.InstallError("download cancelled")
        state["done"], state["total"] = done, total

    def work():
        try:
            state["record"] = install.install_colmap(cuda=cuda, progress=progress, force=force)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            state["error"] = exc

    dlg = QProgressDialog("Looking for the newest COLMAP release…", "Cancel", 0, 1000, win)
    dlg.setWindowTitle("Downloading COLMAP")
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)
    dlg.setValue(0)
    thread = threading.Thread(target=work, name="colmap-download", daemon=True)
    win._colmap_thread = thread
    timer = QTimer(win)
    timer.setInterval(100)

    def tick():
        if dlg.wasCanceled():
            state["cancel"] = True
            dlg.setLabelText("Cancelling…")
        done, total = state["done"], state["total"]
        if total:
            dlg.setValue(int(1000 * done / total))
            dlg.setLabelText(f"Downloading COLMAP: {done / 1e6:.0f} of {total / 1e6:.0f} MB")
        elif done:
            dlg.setLabelText(f"Downloading COLMAP: {done / 1e6:.0f} MB")
        if thread.is_alive():
            return
        timer.stop()
        dlg.close()
        if state["record"]:
            rec = state["record"]
            msg = f"COLMAP {rec['version']} is ready:\n{rec['exe']}"
            win.log(msg.replace("\n", " "))
            QMessageBox.information(win, "COLMAP", msg)
        elif not state["cancel"]:
            win.log(f"COLMAP download failed: {state['error']}")
            QMessageBox.warning(win, "COLMAP", f"The COLMAP download failed:\n{state['error']}\n\n"
                                "Runs use pycolmap meanwhile when it is installed.")

    timer.timeout.connect(tick)
    win._colmap_timer = timer
    thread.start()
    timer.start()
