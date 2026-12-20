#!/usr/bin/env bash
# Quiet-window driver for bzx-trunk-trace on qb1:
# 1. Books all unblocked qb1 cards (skips any cardblock, e.g. card 1 / node 2 fault) for 120 min via book.py,
#    re-adding every 60 s so start pulls earlier whenever ahead work finishes. Does NOT re-add while our own
#    worker lease `fleet-bzx-trunk-trace` is still in windows.tsv (that would push us behind 11:46Z).
#    Waits for busy_now() to drain before starting.
# 2. Holds the chosen unblocked card flock (prefers card 0 / node 1) for the entire window and runs every leg
#    under benchlock (BENCHLOCK_MAXLOAD=2.0, foreign_folds=0):
#    (a) main_retime_bcc: page protocol on pristine bcc256cb4 worktree (cold + 4 warm, AICLK per fold)
#    (b) quiet ABBA (12 pairs each, traced): quiet_aa_floor, quiet_both, quiet_l5, quiet_l1b + summary
#    (c) ladder_record: p150a boltz2 size-ladder fragment re-record on pristine bcc256cb4 (8 threads)
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/quiet_aa_floor.json"
REPEAT="${REPEAT:-12}"
MAIN=/home/ttuser/scratch/bzx-trunk-trace-main-d262
WIN_S=7200
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

cleanup() {
  python3 "$BOOK" rm bzx-trunk-trace >/dev/null 2>&1 || true
  python3 "$BOOK" rm bzx-trunk-trace-c2 >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== QUIET WAIT $(date -u +%FT%TZ) pid=$$ head=$(git rev-parse --short HEAD) main=$(git -C "$MAIN" rev-parse --short HEAD) ==="
prev_start=""
prev_cards=""
CARD=""
start=0
end=0
while :; do
  if python3 "$BOOK" list 2>/dev/null | grep -q "fleet-bzx-trunk-trace"; then
    echo "$(date -u +%TZ) waiting: fleet-bzx-trunk-trace lease active (avoiding self-push behind 11:46Z)"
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
    --note "bcc256cb4 main retime + L1b/L5 quiet ABBA + p150a boltz2 ladder record" 2>&1 | tail -1)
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
echo "=== QUIET START $(date -u +%FT%TZ) card=$CARD cards=$CARDS window=$(date -u -d @"$start" +%TZ)-$(date -u -d @"$end" +%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
python3 "$BOOK" list | sed 's/^/book: /'

retime() {
  local json="$OUT/main_retime_bcc.json"
  [ -s "$json" ] && { echo "--- [main_retime_bcc] exists ---"; return 0; }
  echo "--- QUIET [main_retime_bcc] $(git -C "$MAIN" rev-parse --short HEAD) card $CARD $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" \
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=600 BENCHLOCK_WAIT_S=1200 \
    timeout 1500 /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-main_retime -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$MAIN" --size 512 --repeat 4 \
      --label normal --out "$json" )
  local rc=$?; echo "$(date -u +%TZ) [main_retime_bcc] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

run_leg() {
  local name="$1"; shift
  local json="$OUT/${name}.json"
  [ -s "$json" ] && { echo "--- [$name] exists ---"; return 0; }
  echo "--- QUIET [$name] $* card=$CARD $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=600 BENCHLOCK_WAIT_S=1200 \
    timeout 1500 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
      --repeat "$REPEAT" "$@" --label "$name" --out "$json"
  local rc=$?; echo "$(date -u +%TZ) [$name] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
}

ladder() {
  local done="$OUT/LADDER_RECORD_BCC_DONE"
  [ -e "$done" ] && { echo "--- [ladder_record_bcc] exists ---"; return 0; }
  echo "--- QUIET [ladder_record_bcc] $(git -C "$MAIN" rev-parse --short HEAD) card $CARD $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
    BENCHLOCK_MAXLOAD=2.0 BENCHLOCK_LOAD_WAIT_S=600 BENCHLOCK_WAIT_S=1200 \
    /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-ladder -- \
    timeout 5400 "$PY" scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
      --host-threads 8 --size-ladder-record --size-ladder-fragment ) > "$OUT/ladder_record_bcc.log" 2>&1
  local rc=$?; echo "$(date -u +%TZ) [ladder_record_bcc] rc=$rc load=$(cut -d' ' -f1-3 /proc/loadavg)"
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
