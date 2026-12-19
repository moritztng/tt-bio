#!/usr/bin/env bash
# Quiet-window driver for bzx-trunk-trace on qb1:
# 1. Books all unblocked qb1 cards (currently 0,1,2,3) for 160 min via book.py, re-adding every 60 s so
#    the start pulls earlier whenever ahead work finishes. Waits for busy_now() to drain before starting.
# 2. Holds card 1 flock for the entire window and runs every leg on physical card 1 (our leased card,
#    and the admitted p150a page cell) under benchlock (BENCHLOCK_MAXLOAD=2.0, foreign_folds=0):
#    (a) main_retime: page protocol on pristine d262c83c2 worktree (cold + 4 warm, AICLK per fold)
#    (b) quiet ABBA (12 pairs each, traced): quiet_aa_floor, quiet_both, quiet_l5, quiet_l1b + summary
#    (c) ladder_record: p150a boltz2 size-ladder fragment re-record on pristine d262c83c2 (8 threads)
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/quiet_aa_floor.json"
REPEAT="${REPEAT:-12}"
MAIN=/home/ttuser/scratch/bzx-trunk-trace-main-d262
WIN_S=9600
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=1
export TT_BIO_LEASE_CARDS=1
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

cleanup() {
  python3 "$BOOK" rm bzx-trunk-trace >/dev/null 2>&1 || true
  python3 "$BOOK" rm bzx-trunk-trace-c2 >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== QUIET WAIT $(date -u +%FT%TZ) pid=$$ ==="
prev_start=""
prev_cards=""
while :; do
  CARDS=$("$PY" -c 'import sys; sys.path.insert(0, "/home/ttuser/spd/feed"); import book; cs=[str(c) for c in range(4) if book.blocked(c) is None]; print(",".join(cs) if "1" in cs else "")')
  if [ -z "$CARDS" ]; then
    echo "$(date -u +%TZ) waiting: card 1 blocked"
    sleep 60
    continue
  fi
  read -r start end < <(python3 "$BOOK" add bzx-trunk-trace "$CARDS" "$WIN_S" \
    --note "d262 main retime + L1b/L5 quiet ABBA + p150a boltz2 ladder record" 2>&1 | tail -1)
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
    break
  fi
  sleep 60
done

exec 8>/home/ttuser/spd_qb1_card1.lock
flock 8
echo "=== QUIET START $(date -u +%FT%TZ) cards=$CARDS window=$(date -u -d @"$start" +%TZ)-$(date -u -d @"$end" +%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
python3 "$BOOK" list | sed 's/^/book: /'

retime() {
  local json="$OUT/main_retime.json"
  [ -s "$json" ] && { echo "--- [main_retime] exists ---"; return 0; }
  echo "--- QUIET [main_retime] $(git -C "$MAIN" rev-parse --short HEAD) chip 1 $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" \
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=300 BENCHLOCK_WAIT_S=1200 \
    timeout 1200 /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-main_retime -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$MAIN" --size 512 --repeat 4 \
      --label normal --out "$json" )
  local rc=$?; echo "$(date -u +%TZ) [main_retime] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

run_leg() {
  local name="$1"; shift
  local json="$OUT/${name}.json"
  [ -s "$json" ] && { echo "--- [$name] exists ---"; return 0; }
  echo "--- QUIET [$name] $* $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=300 BENCHLOCK_WAIT_S=1200 \
    timeout 1200 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
      --repeat "$REPEAT" "$@" --label "$name" --out "$json"
  local rc=$?; echo "$(date -u +%TZ) [$name] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

ladder() {
  local done="$OUT/LADDER_RECORD_DONE"
  [ -e "$done" ] && { echo "--- [ladder_record] exists ---"; return 0; }
  echo "--- QUIET [ladder_record] $(git -C "$MAIN" rev-parse --short HEAD) card 1 $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=300 BENCHLOCK_WAIT_S=1200 \
    /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-ladder -- \
    timeout 7200 "$PY" scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
      --host-threads 8 --size-ladder-record --size-ladder-fragment ) > "$OUT/ladder_record.log" 2>&1
  local rc=$?; echo "$(date -u +%TZ) [ladder_record] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
  [ $rc = 0 ] && date -u +%FT%TZ > "$done"
}

retime
run_leg quiet_aa_floor --ab-lever none
run_leg quiet_both --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l5   --ab-attr "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l1b  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" "$SUM" --floor "$FLOOR" "$OUT/quiet_both.json" "$OUT/quiet_l5.json" "$OUT/quiet_l1b.json" | tee "$OUT/quiet_summary.txt"

ladder

date -u +%FT%TZ > "$OUT/QUIET_DONE"
echo "=== QUIET DONE $(date -u +%FT%TZ) ==="
