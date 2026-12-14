#!/usr/bin/env bash
# Stands in for gfortran and gcc while PRIDE PPP-AR builds: a command that
# links a program gets the link flags set for that compiler (static runtime
# libraries), so the programs run on machines without the compilers.
# PRIDE_REAL_<name> is the real compiler, PRIDE_LDFLAGS_<name> the flags.
name=$(basename "$0")
real_var="PRIDE_REAL_$name"
flags_var="PRIDE_LDFLAGS_$name"
real=${!real_var}
for a in "$@"; do
  if [ "$a" = -c ]; then exec "$real" "$@"; fi
done
# shellcheck disable=SC2086
exec "$real" "$@" ${!flags_var:-}
