#!/usr/bin/env bash
# Stands in for gfortran while PRIDE PPP-AR builds: a command that links a
# program gets $PRIDE_LDFLAGS added (static runtime libraries), so the
# programs run on machines without a Fortran compiler.
for a in "$@"; do
  if [ "$a" = -c ]; then exec "$PRIDE_REAL_FC" "$@"; fi
done
# shellcheck disable=SC2086
exec "$PRIDE_REAL_FC" "$@" $PRIDE_LDFLAGS
