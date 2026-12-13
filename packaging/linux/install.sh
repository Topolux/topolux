#!/bin/sh
# Install Topolux for the current user on Linux (no root needed).
#
# From an unpacked release archive:   ./install.sh
# Straight from the latest release:   curl -fsSL https://github.com/Topolux/topolux/releases/latest/download/install.sh | sh
# Remove it again:                     ./install.sh --uninstall
#
# Puts the program in ~/.local/share/topolux, the commands "topolux" and
# "topolux-gui" in ~/.local/bin, and Topolux in the applications menu.
set -eu

REPO="Topolux/topolux"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$DATA/topolux/app"
BIN_DIR="$HOME/.local/bin"
DESKTOP="$DATA/applications/topolux.desktop"
ICON="$DATA/icons/hicolor/256x256/apps/topolux.png"

say() { printf '%s\n' "$*"; }

uninstall() {
    rm -rf "$APP_DIR"
    rm -f "$BIN_DIR/topolux" "$BIN_DIR/topolux-gui" "$DESKTOP" "$ICON"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DATA/applications" || true
    say "Topolux removed. Your projects and settings were left in place."
}

if [ "${1:-}" = "--uninstall" ]; then
    uninstall
    exit 0
fi

case "$(uname -m)" in
    x86_64|amd64) ;;
    *) say "Topolux packages are built for x86_64 Linux; on this machine use: pip install topolux[geo,gui]"; exit 1 ;;
esac

HERE="$(cd "$(dirname "$0")" 2>/dev/null && pwd || echo .)"
TMP=""
cleanup() { if [ -n "$TMP" ]; then rm -rf "$TMP"; fi; }
trap cleanup EXIT

if [ -x "$HERE/topolux/topolux-gui" ]; then
    SRC="$HERE"
else
    command -v curl >/dev/null 2>&1 || { say "curl is needed to download Topolux."; exit 1; }
    say "Finding the latest Topolux release..."
    URL="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
        | grep -o '"browser_download_url": *"[^"]*Linux-x86_64\.tar\.gz"' | head -n 1 | sed 's/.*"\(https[^"]*\)"/\1/')"
    [ -n "$URL" ] || { say "No Linux package was found in the latest release."; exit 1; }
    TMP="$(mktemp -d)"
    say "Downloading $URL"
    curl -fL --progress-bar "$URL" -o "$TMP/topolux.tar.gz"
    tar -xzf "$TMP/topolux.tar.gz" -C "$TMP"
    SRC="$(dirname "$(find "$TMP" -maxdepth 3 -type f -name topolux-gui | head -n 1)")/.."
fi

say "Installing to $APP_DIR"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR" "$BIN_DIR" "$(dirname "$DESKTOP")" "$(dirname "$ICON")"
cp -a "$SRC/topolux/." "$APP_DIR/"
ln -sf "$APP_DIR/topolux" "$BIN_DIR/topolux"
ln -sf "$APP_DIR/topolux-gui" "$BIN_DIR/topolux-gui"
[ -f "$SRC/topolux.png" ] && cp "$SRC/topolux.png" "$ICON"

cat > "$DESKTOP" <<DESK
[Desktop Entry]
Type=Application
Name=Topolux
GenericName=Photogrammetry
GenericName[tr]=Fotogrametri
Comment=Photos to maps, surface models and 3D models
Comment[tr]=Fotoğraflardan harita, yüzey modeli ve 3B model
Exec=$APP_DIR/topolux-gui
Icon=topolux
Terminal=false
Categories=Graphics;Science;Geography;
Keywords=photogrammetry;drone;orthophoto;DSM;3D;
StartupWMClass=topolux-gui
DESK
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DATA/applications" || true

say ""
say "Topolux is installed. Start it from the applications menu, or run: topolux-gui"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) say "Note: $BIN_DIR is not on your PATH yet; log out and back in, or add it to your shell profile." ;;
esac
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && ! "$APP_DIR/topolux-gui" --self-test >/dev/null 2>&1; then
    say "The window could not open here. On Debian or Ubuntu this usually needs: sudo apt install libxcb-cursor0 libegl1"
fi
exit 0
