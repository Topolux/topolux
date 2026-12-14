#!/usr/bin/env bash
# Build PRIDE PPP-AR from a source checkout into a self-contained folder
# and pack it: bin/ (programs and pdp3), table/, config_template, the
# licence and a note on where the source is.
#   build_pride.sh SOURCE_DIR NAME   ->  NAME.tar.gz (NAME/ is kept)
# PRIDE_LDFLAGS, if set, is added to every link (e.g. -static).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
name=$2
out="$PWD/$name"
rm -rf "$out"
mkdir -p "$out/bin"
if [ -n "${PRIDE_LDFLAGS:-}" ]; then
  PRIDE_REAL_FC=$(command -v gfortran)
  export PRIDE_REAL_FC PRIDE_LDFLAGS
  wrap=$(mktemp -d)
  ln -s "$here/fc-wrap.sh" "$wrap/gfortran"
  export PATH="$wrap:$PATH"
fi
make -C "$src/src" clean >/dev/null 2>&1 || true
make -C "$src/src"
make -C "$src/src" install || true
cp "$src"/bin/* "$out/bin/" 2>/dev/null || true
find "$src/src" -maxdepth 3 -type f -perm -u+x ! -name "*.sh" ! -name "*.f*" -exec cp {} "$out/bin/" \; 2>/dev/null || true
cp "$src"/scripts/*.sh "$src"/scripts/*.py "$out/bin/" 2>/dev/null || true
mv "$out/bin/pdp3.sh" "$out/bin/pdp3"
cp -R "$src/table" "$out/table"
cp "$src/scripts/config_template" "$out/config_template" 2>/dev/null || cp "$src"/*/config_template "$out/" || true
cp "$src/LICENSE.txt" "$out/LICENSE.txt"
rev=$(git -C "$src" rev-parse HEAD 2>/dev/null || echo unknown)
cat > "$out/SOURCE.txt" <<TXT
PRIDE PPP-AR, GNSS Research Center, Wuhan University. GPL-3.0 (LICENSE.txt).
Built unchanged from https://github.com/PrideLab/PRIDE-PPPAR at commit $rev.
The source of this build is that commit; Topolux runs these programs as a
separate process and does not link them.
TXT
chmod 755 "$out"/bin/*
if [ "${PRIDE_NO_PACK:-}" != 1 ]; then
  tar -czf "$name.tar.gz" "$name"
  echo "built $name.tar.gz"
fi
