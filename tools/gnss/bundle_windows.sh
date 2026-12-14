#!/usr/bin/env bash
# Run inside Cygwin after build_pride.sh. Adds to the PRIDE folder the
# Cygwin programs pdp3 needs (bash, coreutils, awk, sed, curl, ...) and every
# DLL they and the PRIDE programs load, so the folder runs on Windows
# without Cygwin: <folder>\bin\bash.exe <folder>/bin/pdp3 ...
# The folder becomes the Cygwin root: /bin and /usr/bin are its bin\.
#   bundle_windows.sh FOLDER
set -euo pipefail
root=$(cd "$1" && pwd)
pkgs="bash coreutils gawk sed grep findutils gzip curl wget which tar bc diffutils ca-certificates"
mkdir -p "$root/tmp" "$root/bin" "$root/etc"
dest() {  # where a Cygwin path goes in the folder
  case "$1" in
    /usr/bin/*) echo "$root/bin/${1#/usr/bin/}" ;;
    /usr/lib/*) echo "$root/lib/${1#/usr/lib/}" ;;
    *) echo "$root$1" ;;
  esac
}
for p in $pkgs; do cygcheck -l "$p"; done | sort -u \
  | grep -Ev '^/usr/share/(man|doc|info|locale)/' > "$root/tmp/files"
while read -r f; do
  [ -f "$f" ] || continue
  d=$(dest "$f")
  mkdir -p "$(dirname "$d")"
  cp -L "$f" "$d"
done < "$root/tmp/files"
rm "$root/tmp/files"
for d in /etc/pki /usr/ssl; do
  [ -d "$d" ] || continue
  mkdir -p "$(dest "$d")"
  cp -rL "$d/." "$(dest "$d")/"
done
# DLLs: follow ldd until nothing new turns up.
while :; do
  new=0
  for exe in "$root"/bin/*.exe "$root"/bin/*.dll; do
    [ -e "$exe" ] || continue
    for dll in $(ldd "$exe" 2>/dev/null | awk '$3 ~ "^/usr/bin/" {print $3}'); do
      d=$(dest "$dll")
      if [ ! -e "$d" ]; then cp -L "$dll" "$d"; new=1; fi
    done
  done
  [ $new = 0 ] && break
done
du -sh "$root"
