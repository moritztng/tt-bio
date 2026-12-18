#!/bin/bash
# rfn-wh-token: grade the 336 b4 counterbalanced ABBA (cand = the five token levers, base = main)
# on the CPU, with perf/rfd4/grade/grade_wh.py. The two cells of each arm come from different
# .103 output dirs (ab336a holds cand-a + base-a, ab336b holds base-b + cand-b), so the work dir
# is assembled here by symlink and grade_wh.py runs with --no-pull.
set -eu
WT=$(cd "$(dirname "$0")/../../.." && pwd)
SRC=${SRC:-/home/moritz/.coworker/state/rfn/whtok2/103}
WORK=${WORK:-$HOME/scratch/rfn-wh-token-grade}
mkdir -p "$WORK"
for pair in ab336a:cand-a ab336a:base-a ab336b:base-b ab336b:cand-b; do
  d=${pair%%:*}; c=${pair#*:}
  if [ -d "$SRC/$d/$c" ]; then ln -sfnT "$SRC/$d/$c" "$WORK/$c"
  else echo "note: $c not run yet, grading without it"; rm -f "$WORK/$c"; fi
done
exec /home/moritz/rfd4-cpu-venv/bin/python "$WT/perf/rfd4/grade/grade_wh.py" \
  --no-pull --base base --arms cand --work "$WORK" "$@"
