#!/usr/bin/env bash
# Quiet-window ABBA for bzx-trunk-trace (orchestrator pass 86): the loaded 02:18-03:15Z legs on card 1
# were lower bounds (A/A floor 0.073 s at load ~9). This waits for the bzx-trunk-trace booking on every
# usable qb1 card (book.py, re-added each minute so the start only moves earlier), then runs A/A floor,
# both, L5 and L1b back to back on card 2 with 12 ABBA pairs each (11 graded after the cold pair).
set -uo pipefail
WT=/home/ttuser/.coworker/wt/bzx-trunk-trace
PY=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
OUT="$WT/perf/bzx_trunk_trace"
SUM="$OUT/summarize_ab.py"
FLOOR="$OUT/quiet_aa_floor.json"
CARDS=0,1,2
REPEAT="${REPEAT:-12}"
cd "$WT" || exit 1
export PYTHONPATH="$WT"
export TT_VISIBLE_DEVICES=2
export TT_BIO_LEASE_CARDS=2
export TT_BIO_LEASE_HOLDER=worker:bzx-trunk-trace

echo "=== QUIET WAIT $(date -u +%FT%TZ) pid=$$ ==="
while :; do
  read -r start end < <(python3 "$BOOK" add bzx-trunk-trace "$CARDS" 1800 \
    --note "L1b/L5 quiet ABBA, all usable cards (floor+both+l5+l1b)" | tail -1)
  now=$(date +%s)
  if [ -n "${start:-}" ] && [ "$now" -ge "$start" ]; then break; fi
  sleep 60
done
echo "=== QUIET START $(date -u +%FT%TZ) window=$(date -u -d @"$start" +%TZ)-$(date -u -d @"$end" +%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) ==="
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
  echo "$(date -u +%TZ) [$name] rc=$?"
}

run_leg quiet_aa_floor --ab-lever none
run_leg quiet_both --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE,tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l5   --ab-attr "tt_bio.boltz2:_B2_FAST_DIFF_HOST"
run_leg quiet_l1b  --ab-attr "tt_bio.tenstorrent:_B2_PERSISTENT_DIFF_TRACE"

echo "=== SUMMARY ==="
"$PY" "$SUM" --floor "$FLOOR" "$OUT/quiet_both.json" "$OUT/quiet_l5.json" "$OUT/quiet_l1b.json" | tee "$OUT/quiet_summary.txt"
python3 "$BOOK" rm bzx-trunk-trace
date -u +%FT%TZ > "$OUT/QUIET_DONE"
echo "=== QUIET DONE $(date -u +%FT%TZ) ==="
