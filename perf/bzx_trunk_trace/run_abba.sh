#!/usr/bin/env bash
# Traced ABBA legs for bzx-trunk-trace (L1b persistent diffusion trace, L5 overlapped B=1 host loop) on
# qb1 card 1, graded against an A/A floor measured in the same window (summarize_ab.py, copied from
# wk/bzx-atom-fuse 848030dac: qb1 is never below load 2, so a loadavg gate measures nothing).
# AICLK >= 1300 MHz during both folds of a pair stays a hard gate. Each leg takes benchlock for its
# own run so other rows interleave between legs.
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/abba_aa_floor.json"
REPEAT="${REPEAT:-10}"
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=1
export TT_BIO_LEASE_CARDS=1
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

echo "=== ABBA START $(date -u +%FT%TZ) host=$(hostname) card=1 repeat=$REPEAT load=$(cut -d' ' -f1-3 /proc/loadavg) ==="

run_leg() {
  local name="$1"
  local flag="$2"
  local val="$3"
  local json="$OUT/${name}.json"
  local attempt=0
  local rc
  while [ "$attempt" -lt 3 ]; do
    attempt=$((attempt + 1))
    if [ -s "$json" ] && ! "$PY" "$SUM" "$json" | grep -q NEED_MORE; then
      echo "--- [$name] already graded ---"
      return 0
    fi
    echo "--- ABBA [$name] attempt=$attempt $flag $val $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) ---"
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=420 BENCHLOCK_WAIT_S=10800 \
      timeout 3000 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
      "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
        --repeat "$REPEAT" "$flag" "$val" --label "$name" --out "$json"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "$(date -u +%TZ) [$name] rc=$rc, retrying in 60s"
      sleep 60
      continue
    fi
    if "$PY" "$SUM" --floor "$FLOOR" "$json" | tee /dev/stderr | grep -q NEED_MORE; then
      echo "$(date -u +%TZ) [$name] too few clocked pairs, archiving and retrying"
      mv "$json" "$OUT/${name}.lowclk.$(date -u +%H%M%S).json"
      sleep 30
      continue
    fi
    return 0
  done
  echo "ERROR: [$name] no graded run after 3 attempts"
  return 1
}

run_leg abba_aa_floor --ab-lever none
run_leg abba_both --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg abba_l5   --ab-attr "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg abba_l1b  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" "$SUM" --floor "$FLOOR" "$OUT/abba_both.json" "$OUT/abba_l5.json" "$OUT/abba_l1b.json" | tee "$OUT/abba_summary.txt"
date -u +%FT%TZ > "$OUT/ABBA_DONE"
echo "=== ABBA DONE $(date -u +%FT%TZ) ==="
