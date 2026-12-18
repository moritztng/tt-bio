#!/usr/bin/env bash
# bxf-ddev2: re-score an already-pulled fast_grade pair on qb1 (no device time; sample scores come from the cache).
# Usage: fast_grade_regrade.sh [GRADE_DIR] [SET ...]   default dir conf/kestrel/work/bxf-ddev2/fast_grade, sets s11 s512
set -u
G=${1:-/home/ttuser/conf/kestrel/work/bxf-ddev2/fast_grade}; shift 2>/dev/null || true
SETS=${*:-"s11 s512"}
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
cd "$WT" || exit 1
for s in $SETS; do
  PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$G/${s}-base" "$G/${s}-cand" \
      --base fastbase --test fastnk_b8_ws --mode fast \
      --data /home/ttuser/spd-data --out "$G/report-${s}.md" > "$G/regrade-${s}.log" 2>&1
  rc=$?   # before any command substitution: $(date) would clobber it
  echo "$(date -u +%FT%TZ) regrade $s rc=$rc" >> "$G/runs.txt"
done
