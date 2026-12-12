# Packaging

Recipes for the ready-to-run packages on the release page. They bundle Python,
Topolux, PySide6, pycolmap and pyproj, so people install Topolux like any other
program. The `Installers` workflow builds and tries them on every change here and
attaches them to the release for a `v*` tag.

| File | Makes |
|------|-------|
| `topolux.spec` | the PyInstaller bundle `dist/topolux/` (programs `topolux-gui` and `topolux`), and `dist/Topolux.app` on macOS |
| `make_icons.py` | `build/icons/topolux.ico`, `.icns` and `.png` from `docs/assets/topolux-icon-512.png` |
| `windows/topolux.iss` | `Topolux-<version>-Windows-Setup.exe` with Inno Setup 6 |
| `linux/make_tarball.sh` | `Topolux-<version>-Linux-x86_64.tar.gz`, with `install.sh` inside |
| `linux/install.sh` | installs for the current user; also attached to the release on its own |
| `macos/make_dmg.sh` | `Topolux-<version>-macOS-arm64.dmg` |

Build by hand (Topolux must be installed in the Python that runs PyInstaller,
not as an editable install):

```
pip install ".[geo,gui]" pyinstaller
python packaging/make_icons.py
pyinstaller packaging/topolux.spec --noconfirm
sh packaging/linux/make_tarball.sh 1.4.0                                # Linux
sh packaging/macos/make_dmg.sh 1.4.0                                    # macOS
iscc /DAppVersion=1.4.0 packaging\windows\topolux.iss                   # Windows
```

On Windows build the wheel first and repair it with `delvewheel`, so that the
OpenMP runtime is bundled; the workflow shows the steps.
