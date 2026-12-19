#!/usr/bin/env bash
# Run this chip's reproduce arms in order, waiting a busy card out. Args: <chip> then one quoted arg-string per arm.
set -u
CHIP="$1"; shift
for ARM in "$@"; do
  # shellcheck disable=SC2086
  set -- $ARM
  NAME="$1"
  for try in $(seq 1 60); do
    ./leg2.sh "$CHIP" "$@"
    if grep -q '"verdict"' "out/$NAME.json" 2>/dev/null; then break; fi
    if grep -q 'DeviceInUseError' "logs/$NAME.log" 2>/dev/null; then sleep 300; continue; fi
    break
  done
  set -- "$CHIP"
done
