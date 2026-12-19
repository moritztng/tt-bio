#!/usr/bin/env bash
# Timed ABBA for the two gated (numerics-moving) riders of dit_fc12g_b2a_96 on one qb2 card (arg 1, default 0), graded against an
# A/A floor from the same window (summarize_ab.py --floor, from wk/bzx-atom-fuse 848030dac). Screening only told
# us ~-0.065/-0.071 s from 3 loaded folds; this decides whether either is worth a 44-fold grade in STACKS.md.
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-dit-grid
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/perf/bzx_dit_grid/out/riders
SUM=$WT/perf/bzx_dit_grid/summarize_ab.py
FLOOR=$OUT/ab_aa_floor.json
REPEAT=${REPEAT:-9}
CARD=${1:-0}
mkdir -p "$OUT"; cd "$WT" || exit 1
export PYTHONPATH=$WT TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid
echo "=== RIDERS START $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) card=$CARD repeat=$REPEAT ==="
run_leg() {
  local label="$1"
  local levers="$2"
  local jf="$OUT/ab_${label}.json"
  local attempt=0 rc
  while [ "$attempt" -lt 3 ]; do
    attempt=$((attempt + 1))
    echo "--- ABBA [$label] attempt=$attempt levers=$levers $(date -u +%FT%TZ) loadavg=$(cat /proc/loadavg) ---"
    BENCHLOCK_MAXLOAD=99 BENCHLOCK_LOAD_WAIT_S=60 BENCHLOCK_WAIT_S=7200 \
      timeout 9000 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-dit-grid-$label" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$REPEAT" --ab-lever "$levers" --label "$label" --out "$jf"
    rc=$?
    if [ "$rc" -ne 0 ]; then echo "$(date -u +%T) [$label] rc=$rc, retry in 60s"; sleep 60; continue; fi
    if "$PY" "$SUM" --floor "$FLOOR" "$jf" | grep -q NEED_MORE; then
      echo "[$label] too few clocked pairs, archiving"; mv "$jf" "$OUT/ab_${label}.lowclk.$(date -u +%H%M%S).json"; continue
    fi
    return 0
  done
  return 1
}
run_leg aa_floor none
run_leg fc12g_fpu dit_fc12g_fpu
run_leg fc12g_f32 dit_fc12g_f32
"$PY" "$SUM" --floor "$FLOOR" "$FLOOR" "$OUT/ab_fc12g_fpu.json" "$OUT/ab_fc12g_f32.json" | tee "$OUT/summary.txt"
date -u +%FT%TZ > "$OUT/RIDERS_DONE"
echo "=== RIDERS DONE $(date -u +%FT%TZ) ==="
