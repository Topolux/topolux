#!/bin/sh
# Pack dist/Topolux.app into a disk image with a shortcut to Applications.
#   sh packaging/macos/make_dmg.sh 1.4.0
set -eu
VERSION="$1"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$ROOT/dist/Topolux.app" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
OUT="$ROOT/dist/Topolux-$VERSION-macOS-arm64.dmg"
rm -f "$OUT"
hdiutil create -volname "Topolux $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$OUT"
echo "$OUT"
