#!/bin/sh
# Pack dist/topolux with the installer script and icon into a tar.gz.
#   sh packaging/linux/make_tarball.sh 1.4.0
set -eu
VERSION="$1"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NAME="Topolux-$VERSION-Linux-x86_64"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir "$STAGE/$NAME"
cp -a "$ROOT/dist/topolux" "$STAGE/$NAME/topolux"
cp "$ROOT/packaging/linux/install.sh" "$STAGE/$NAME/install.sh"
cp "$ROOT/build/icons/topolux.png" "$STAGE/$NAME/topolux.png"
cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$STAGE/$NAME/"
tar -C "$STAGE" -czf "$ROOT/dist/$NAME.tar.gz" "$NAME"
echo "$ROOT/dist/$NAME.tar.gz"
