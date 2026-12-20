#!/usr/bin/env bash
# Lean quiet-window driver for bzx-trunk-trace on qb1 (targets origin/main a09df4ef5):
# - Books all unblocked qb1 cards for 30 min (1800 s) instead of 2 h (no stale ladder_record_bcc bundled).
# - Skips re-adding while our own worker lease `fleet-bzx-trunk-trace` is active.
# - Runs under benchlock (BENCHLOCK_MAXLOAD=2.0, foreign_folds=0):
#   1. main_retime_a09: page protocol on pristine a09df4ef5 (cold + 4 warm, AICLK per fold)
#   2. quiet ABBA (12 pairs each, traced): quiet_aa_floor, quiet_both, quiet_l5, quiet_l1b + summary
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/quiet_aa_floor.json"
REPEAT="${REPEAT:-12}"
MAIN=/home/ttuser/scratch/bzx-trunk-trace-main-d262
WIN_S=1800
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

cleanup() {
  python3 "$BOOK" rm bzx-trunk-trace >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== QUIET3 WAIT $(date -u +%FT%TZ) pid=$$ head=$(git rev-parse --short HEAD) main=$(git -C "$MAIN" rev-parse --short HEAD) ==="
prev_start=""
prev_cards=""
CARD=""
start=0
end=0
while :; do
  if python3 "$BOOK" list 2>/dev/null | grep -q "fleet-bzx-trunk-trace"; then
    echo "$(date -u +%TZ) waiting: fleet-bzx-trunk-trace lease active"
    sleep 60
    continue
  fi
  CARDS=$("$PY" -c 'import sys; sys.path.insert(0, "/home/ttuser/spd/feed"); import book; print(",".join(str(c) for c in range(4) if book.blocked(c) is None))')
  if [ -z "$CARDS" ]; then
    echo "$(date -u +%TZ) waiting: no unblocked cards"
    sleep 60
    continue
  fi
  read -r start end < <(python3 "$BOOK" add bzx-trunk-trace "$CARDS" "$WIN_S" \
    --note "a09df4ef5 main retime + L1b/L5 (fixed _fast_steered) quiet ABBA 30m" 2>&1 | tail -1)
  if ! [[ "${start:-}" =~ ^[0-9]+$ && "${end:-}" =~ ^[0-9]+$ ]]; then
    echo "$(date -u +%TZ) book.py add retry (cards=$CARDS got: $start $end)"
    sleep 60
    continue
  fi
  if [ "$start" != "$prev_start" ] || [ "$CARDS" != "$prev_cards" ]; then
    echo "$(date -u +%TZ) booked cards=$CARDS window=$(date -u -d @"$start" +%FT%TZ)-$(date -u -d @"$end" +%FT%TZ)"
    prev_start="$start"
    prev_cards="$CARDS"
  fi
  now=$(date +%s)
  if [ "$now" -ge "$start" ] \
     && "$PY" -c 'import sys; sys.path.insert(0, "/home/ttuser/spd/feed"); import book; sys.exit(0 if not book.busy_now() else 1)'; then
    CARD="${CARDS%%,*}"
    break
  fi
  sleep 60
done

export TT_VISIBLE_DEVICES="$CARD"
export TT_BIO_LEASE_CARDS="$CARD"
exec 8>"/home/ttuser/spd_qb1_card${CARD}.lock"
flock 8
echo "=== QUIET3 START $(date -u +%FT%TZ) card=$CARD cards=$CARDS window=$(date -u -d @"$start" +%TZ)-$(date -u -d @"$end" +%TZ) load=$(cut -d" " -f1-3 /proc/loadavg) ==="
python3 "$BOOK" list | sed "s/^/book: /"

retime() {
  local json="$OUT/main_retime_a09.json"
  [ -s "$json" ] && { echo "--- [main_retime_a09] exists ---"; return 0; }
  echo "--- QUIET3 [main_retime_a09] $(git -C "$MAIN" rev-parse --short HEAD) card $CARD $(date -u +%FT%TZ) load=$(cut -d" " -f1-3 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" \
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=600 BENCHLOCK_WAIT_S=1200 \
    timeout 900 /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-main_retime -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$MAIN" --size 512 --repeat 4 \
      --label normal --out "$json" )
  local rc=$?; echo "$(date -u +%TZ) [main_retime_a09] rc=$rc load=$(cut -d" " -f1-3 /proc/loadavg)"
}

run_leg() {
  local name="$1"; shift
  local json="$OUT/${name}.json"
  [ -s "$json" ] && { echo "--- [$name] exists ---"; return 0; }
  echo "--- QUIET3 [$name] $* card=$CARD $(date -u +%FT%TZ) load=$(cut -d" " -f1-3 /proc/loadavg) ---"
  BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=600 BENCHLOCK_WAIT_S=1200 \
    timeout 900 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
      --repeat "$REPEAT" "$@" --label "$name" --out "$json"
  local rc=$?; echo "$(date -u +%TZ) [$name] rc=$rc load=$(cut -d" " -f1-3 /proc/loadavg)"
}

retime
run_leg quiet_aa_floor --ab-lever none
run_leg quiet_both --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l5   --ab-attr "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l1b  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" "$SUM" --floor "$FLOOR" "$OUT/quiet_both.json" "$OUT/quiet_l5.json" "$OUT/quiet_l1b.json" | tee "$OUT/quiet_summary.txt"

date -u +%FT%TZ > "$OUT/QUIET3_DONE"
echo "=== QUIET3 DONE $(date -u +%FT%TZ) ==="
