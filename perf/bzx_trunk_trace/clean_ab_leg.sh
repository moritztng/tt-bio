#!/usr/bin/env bash
set -euo pipefail
# --check: only report admissibility (0 quiet, 75 busy); otherwise exec the command when quiet.
check=0; [ "${1:-}" = "--check" ] && { check=1; shift; }
# Refuse to run if benchlock.sh timed out LOADWAIT and proceeded under load.
load1=$(cut -d" " -f1 /proc/loadavg)
if ! awk -v a="$load1" -v b="2.0" "BEGIN{exit !(a+0 <= b+0)}"; then
  echo "clean_ab_leg: REFUSING contaminated window load=$load1 > 2.0 (exiting 75 to release benchlock)" >&2
  exit 75
fi
# Also verify no other process currently holds /dev/tenstorrent/3 (physical card 3)
# or any actively burning TT device fd.
for d in /proc/[0-9]*/fd; do
  pid=${d%/fd}; pid=${pid#/proc/}
  [ "$pid" = "$$" ] && continue
  if readlink "$d"/* 2>/dev/null | grep -q "^/dev/tenstorrent"; then
    t0=$(awk "{sub(/^.*\) /,\"\"); print \$12+\$13}" "/proc/$pid/stat" 2>/dev/null || echo 0)
    sleep 1
    t1=$(awk "{sub(/^.*\) /,\"\"); print \$12+\$13}" "/proc/$pid/stat" 2>/dev/null || echo 0)
    if [ "$((t1 - t0))" -ge 2 ]; then
      echo "clean_ab_leg: REFUSING active foreign TT holder pid=$pid (ticks $((t1-t0))), exiting 75" >&2
      exit 75
    fi
  fi
done
[ "$check" = 1 ] && exit 0
exec "$@"
