#!/usr/bin/env bash
# Second attempt at lastlev: chips 0 and 1 are free (checked live), so no pid wait. One process a chip.
set -u
BASE=/home/ttuser/bxf/bxf-rfd4
OUT="$BASE/lastlev"
LOG="$OUT/logs/chain2.log"
mkdir -p "$OUT/logs"
echo $$ > "$OUT/logs/chain2.pid"
exec >> "$LOG" 2>&1
echo "=== $(date -u +%FT%TZ) lastlev attempt 2 starting on chips 0,1 ==="
"$BASE/run_lastlev.sh" 0 width &
A=$!
"$BASE/run_lastlev.sh" 1 levers &
B=$!
wait $A $B
echo "=== $(date -u +%FT%TZ) lastlev chain2 done ==="
