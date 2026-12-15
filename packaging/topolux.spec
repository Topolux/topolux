# PyInstaller recipe for the Topolux desktop bundle (Windows, Linux, macOS).
#
#   python packaging/make_icons.py
#   pyinstaller packaging/topolux.spec --noconfirm
#
# Makes dist/topolux/ with two programs, topolux-gui (the window) and topolux (the
# command line), and on macOS also dist/Topolux.app. Topolux must be installed in
# the Python that runs PyInstaller (pip install ".[geo,gui]"), not as an editable install.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821 - set by PyInstaller
ICONS = ROOT / "build" / "icons"

datas, binaries, hidden = [], [], []
datas += collect_data_files("topolux", excludes=["**/__pycache__/**"])
datas += copy_metadata("topolux")  # the stage and plugin entry points live in the metadata
datas += [(str(ROOT / "python" / "topolux" / "splat" / "gsplat_train.py"), "topolux/splat")]  # run by the splatting Python
hidden += collect_submodules("topolux", filter=lambda m: ".splat.engines" not in m)
# pi-heif (HEIC photos) has no PyInstaller hook, ezdxf (DXF) imports its entity modules late and
# reportlab (PDF report) loads its fonts and renderers by name; OpenCV and rawpy have their own hooks
for pkg in ("pycolmap", "pyproj", "pi_heif", "ezdxf", "reportlab"):
    try:
        d, b, h = collect_all(pkg)
    except Exception:  # not installed on this platform
        continue
    datas += d
    binaries += b
    hidden += h
if sys.platform == "win32":
    # a wheel repaired by delvewheel keeps the OpenMP runtime (vcomp140.dll) in topolux.libs
    try:
        from PyInstaller.utils.hooks import collect_delvewheel_libs_directory

        datas, binaries = collect_delvewheel_libs_directory("topolux", datas=datas, binaries=binaries)
    except Exception:
        pass
for pkg in ("pydantic", "jinja2", "numpy", "pillow", "pycolmap", "pyproj", "opencv-python-headless", "pi-heif",
            "rawpy", "ezdxf", "reportlab"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

excludes = ["torch", "gsplat", "tkinter", "matplotlib", "IPython", "pytest",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick"]

icon = None
if sys.platform == "win32":
    icon = str(ICONS / "topolux.ico")
elif sys.platform == "darwin":
    icon = str(ICONS / "topolux.icns")


def analysis(script):
    return Analysis(  # noqa: F821
        [str(ROOT / "packaging" / "launchers" / script)],
        pathex=[],
        binaries=binaries,
        datas=datas,
        hiddenimports=hidden,
        excludes=excludes,
        noarchive=False,
    )


gui_a = analysis("topolux_gui.py")
cli_a = analysis("topolux_cli.py")

gui_pyz = PYZ(gui_a.pure)  # noqa: F821
cli_pyz = PYZ(cli_a.pure)  # noqa: F821

gui_exe = EXE(  # noqa: F821
    gui_pyz, gui_a.scripts, [], exclude_binaries=True, name="topolux-gui", console=False,
    icon=icon, upx=False,
)
cli_exe = EXE(  # noqa: F821
    cli_pyz, cli_a.scripts, [], exclude_binaries=True, name="topolux", console=True,
    icon=icon, upx=False,
)

coll = COLLECT(  # noqa: F821
    gui_exe, gui_a.binaries, gui_a.datas,
    cli_exe, cli_a.binaries, cli_a.datas,
    name="topolux", upx=False,
)

if sys.platform == "darwin":
    from topolux import __version__

    app = BUNDLE(  # noqa: F821
        coll,
        name="Topolux.app",
        icon=icon,
        bundle_identifier="org.topolux.Topolux",
        version=__version__,
        info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": __version__,
                    "LSMinimumSystemVersion": "14.0"},
    )
