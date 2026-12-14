#!/usr/bin/env bash
# Run inside an MSYS2 shell after build_pride.sh. Adds to the PRIDE folder
# the MSYS2 programs pdp3 needs (bash, coreutils, awk, sed, curl, ...) and
# every DLL they and the PRIDE programs load, so the folder runs on Windows
# without MSYS2: <folder>/usr/bin/bash.exe <folder>/bin/pdp3 ...
#   bundle_msys.sh FOLDER
set -euo pipefail
root=$(cd "$1" && pwd)
pkgs="bash coreutils gawk sed grep findutils gzip curl wget which tar bc diffutils ca-certificates"
mkdir -p "$root/tmp" "$root/usr/bin"
for p in $pkgs; do pacman -Qlq "$p"; done | sort -u \
  | grep -v '/$' | grep -Ev '^/usr/share/(man|doc|info|locale)/' > "$root/tmp/files"
while read -r f; do
  [ -e "$f" ] || continue
  mkdir -p "$root$(dirname "$f")"
  cp -L "$f" "$root$f"
done < "$root/tmp/files"
rm "$root/tmp/files"
mkdir -p "$root/etc/pki" "$root/usr/ssl"
cp -rL /etc/pki/. "$root/etc/pki/" 2>/dev/null || true
cp -rL /usr/ssl/. "$root/usr/ssl/" 2>/dev/null || true
# DLLs: follow ldd until nothing new turns up.
while :; do
  new=0
  for exe in "$root"/usr/bin/*.exe "$root"/usr/bin/*.dll "$root"/bin/*.exe; do
    [ -e "$exe" ] || continue
    for dll in $(ldd "$exe" 2>/dev/null | awk '$3 ~ "^/usr/bin/" {print $3}'); do
      if [ ! -e "$root$dll" ]; then cp -L "$dll" "$root$dll"; new=1; fi
    done
  done
  [ $new = 0 ] && break
done
du -sh "$root"
