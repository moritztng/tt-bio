#!/usr/bin/env bash
# Quiet-window ABBA for bzx-trunk-trace (orchestrator pass 86): the loaded 02:18-03:15Z legs on card 1
# were lower bounds (A/A floor 0.073 s at load ~9). This waits for the bzx-trunk-trace booking on every
# usable qb1 card (book.py, re-added each minute so the start only moves earlier), then runs A/A floor,
# (15:30Z 12-19: books cards 0,1 only; card 2 is this row's own fleet booking, which pushed a 0,1,2 window
# behind it. At the start it waits until nobody but this row holds card 2 and no process has its node open;
# card N is book.nodes()[N], sysfs order by PCI address, so card 2 is /dev/tenstorrent/3 on qb1.)
# both, L5 and L1b back to back on card 2 with 12 ABBA pairs each (11 graded after the cold pair).
# Orchestrator 06:08Z 12-19 (retargeted 15:16Z to d262c83c2): first one page-protocol timing of main on chip 1 (xmodel_ab, 512 aa,
# shipped defaults, cold + 4 warm, AICLK sampled during each fold), the admission re-time of the cell.
# Orchestrator 15:38Z: then the owed p150a boltz2 size-ladder fragment re-record on d262c83c2 (card 1, 8 host
# threads, --size-ladder-fragment, record only: ~76 min last time), then the ABBA legs. Booking 3 h.
# 20:20Z 12-19: qb1 rebooted at 20:00Z and every chip came back dirty; the start also waits for chip_recover.py
# to clear cardblock-qb1-2 and -3 (cardblock files are node-numbered: book card 1 = node 2, card 2 = node 3).
# Both main legs run in a pristine git worktree of d262c83c2 (release_gate stamps `git rev-parse`).
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/quiet_aa_floor.json"
CARDS=0,1
REPEAT="${REPEAT:-12}"
MAIN=/home/ttuser/scratch/bzx-trunk-trace-main-d262
WIN_S=10800
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

echo "=== QUIET WAIT $(date -u +%FT%TZ) pid=$$ ==="
while :; do
  read -r start end < <(python3 "$BOOK" add bzx-trunk-trace "$CARDS" "$WIN_S" \
    --note "d262 main retime + p150a boltz2 ladder record + L1b/L5 quiet ABBA" | tail -1)
  now=$(date +%s)
  if [ -n "${start:-}" ] && [ "$now" -ge "$start" ] \
     && ! python3 "$BOOK" active 2 --except fleet-bzx-trunk-trace >/dev/null \
     && [ ! -e /home/ttuser/.coworker/state/cardblock-qb1-2 ] && [ ! -e /home/ttuser/.coworker/state/cardblock-qb1-3 ] \
     && "$PY" -c "import sys; sys.path.insert(0, '/home/ttuser/spd/feed'); import book; sys.exit(2 in book.busy_now())"; then break; fi
  sleep 60
done
echo "=== QUIET START $(date -u +%FT%TZ) window=$(date -u -d @"$start" +%TZ)-$(date -u -d @"$end" +%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
python3 "$BOOK" add bzx-trunk-trace-c2 2 "$WIN_S" --now --note "card 2 hold for the bzx-trunk-trace quiet legs" >/dev/null
python3 "$BOOK" list | sed 's/^/book: /'

run_leg() {
  local name="$1"; shift
  local json="$OUT/${name}.json"
  [ -s "$json" ] && { echo "--- [$name] exists ---"; return 0; }
  echo "--- QUIET [$name] $* $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) ---"
  BENCHLOCK_MAXLOAD=99 BENCHLOCK_WAIT_S=1200 \
    timeout 900 /home/ttuser/.coworker/scripts/benchlock.sh "bzx-trunk-trace-$name" -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --trace \
      --repeat "$REPEAT" "$@" --label "$name" --out "$json"
  local rc=$?; echo "$(date -u +%TZ) [$name] rc=$rc"
}

retime() {
  local json="$OUT/main_retime.json"
  [ -s "$json" ] && { echo "--- [main_retime] exists ---"; return 0; }
  echo "--- QUIET [main_retime] $(git -C "$MAIN" rev-parse --short HEAD) chip 1 $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 \
    BENCHLOCK_MAXLOAD=99 BENCHLOCK_WAIT_S=1200 \
    timeout 900 /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-main_retime -- \
    "$PY" perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$MAIN" --size 512 --repeat 4 \
      --label normal --out "$json" )
  local rc=$?; echo "$(date -u +%TZ) [main_retime] rc=$rc"
}

ladder() {
  local done="$OUT/LADDER_RECORD_DONE"
  [ -e "$done" ] && { echo "--- [ladder_record] exists ---"; return 0; }
  echo "--- QUIET [ladder_record] $(git -C "$MAIN" rev-parse --short HEAD) card 1 $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg) ---"
  ( cd "$MAIN" && PYTHONPATH="$MAIN" TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
    BENCHLOCK_MAXLOAD=99 BENCHLOCK_WAIT_S=1200 \
    flock /home/ttuser/spd_qb1_card1.lock /home/ttuser/.coworker/scripts/benchlock.sh bzx-trunk-trace-ladder -- \
    timeout 7200 "$PY" scripts/release_gate.py --model size-ladder --size-ladder-models boltz2 \
      --host-threads 8 --size-ladder-record --size-ladder-fragment ) > "$OUT/ladder_record.log" 2>&1
  local rc=$?; echo "$(date -u +%TZ) [ladder_record] rc=$rc"
  [ $rc = 0 ] && date -u +%FT%TZ > "$done"
}

retime
ladder
run_leg quiet_aa_floor --ab-lever none
run_leg quiet_both --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l5   --ab-attr "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l1b  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" "$SUM" --floor "$FLOOR" "$OUT/quiet_both.json" "$OUT/quiet_l5.json" "$OUT/quiet_l1b.json" | tee "$OUT/quiet_summary.txt"
python3 "$BOOK" rm bzx-trunk-trace
python3 "$BOOK" rm bzx-trunk-trace-c2
date -u +%FT%TZ > "$OUT/QUIET_DONE"
echo "=== QUIET DONE $(date -u +%FT%TZ) ==="
