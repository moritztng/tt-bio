#!/bin/bash
# p150a (qb1 card 0, booked via book.py) correctness + device-time check for the two 96-core token-DiT levers.
# Wall-clock ABBA is not attempted here: qb1's same-window A/A floor reads ~1.15 s/pair under SPD load, 9x the lever.
# Tracy device time per program is not moved by host co-tenancy, so it is the p150a instrument.
set -u
WT=/home/ttuser/scratch/bzx-dit-grid-p150
cd "$WT" || exit 1
OUTD=$WT/perf/bzx_dit_grid/out/p150
mkdir -p "$OUTD"
PYW=/home/ttuser/tt-bio-dev/env/bin/python3
BOOK=/home/ttuser/spd/feed/book.py
CARD=0
export TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-dit-grid
ts() { date -u +%FT%TZ; }
echo "=== P150 TRACY START $(ts) head=$(git rev-parse --short HEAD) card=$CARD ==="

# Wait for the booked window: nobody else booked on card 0 now, and no process holds /dev/tenstorrent/0.
while :; do
  python3 $BOOK add bzx-dit-grid $CARD 3600 --note "dit-grid p150a smoke + Tracy on/off" >/dev/null 2>&1
  if ! python3 $BOOK active $CARD --except bzx-dit-grid >/dev/null 2>&1 && ! fuser /dev/tenstorrent/$CARD >/dev/null 2>&1; then
    break
  fi
  sleep 60
done
echo "card $CARD clear $(ts) loadavg=$(cat /proc/loadavg) aiclk=$(cat /sys/class/tenstorrent/tenstorrent!$CARD/tt_aiclk 2>/dev/null)"

OFF_LEVERS=$(PYTHONPATH=$WT $PYW -c "from tt_bio.boltz2 import BH_LEVERS_NORMAL as L; print(','.join(sorted(L-{'dit_gres_96','dit_fc12g_b2a_96'})))")

tracy_arm() {  # $1 arm name, $2 TT_BIO_LEVERS value or empty for model default
  ( export TT_METAL_HOME=/home/ttuser/tt-metal-b2z
    export PYTHONPATH=$WT:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools:$TT_METAL_HOME
    unset LD_LIBRARY_PATH
    export PATH=/home/ttuser/tt-bio-dev/env/bin:$PATH
    [ -n "$2" ] && export TT_BIO_LEVERS="$2"
    rm -rf "$OUTD/prof_$1"
    ( while sleep 5; do echo "$(date -u +%T) $(cat /sys/class/tenstorrent/tenstorrent!$CARD/tt_aiclk)"; done ) > "$OUTD/aiclk_$1.log" &
    local sp=$!
    timeout 1500 $PYW -m tracy -r --no-op-info-cache --op-support-count 60000 -o "$OUTD/prof_$1" -- \
      perf/bzx_d3/step_census.py --mode profile --reps 3 --warm-steps 4 --recycles 0 --out "$OUTD/prof_$1.json"
    local rc=$?
    kill $sp
    echo "tracy $1 rc=$rc $(ts) loadavg=$(cat /proc/loadavg)"
    env PYTHONPATH=$WT $PYW perf/bzx_d3/step_report.py "$OUTD/prof_$1" --reps 3 --out "$OUTD/split_$1.json" > "$OUTD/split_$1.txt" 2>&1
    echo "report $1 rc=$? $(ts)"; head -n 20 "$OUTD/split_$1.txt" )
}

echo "--- smoke 512_normal $(ts) ---"
timeout 1500 env PYTHONPATH=$WT $PYW perf/bzx_dit_grid/verify_suite.py smokes --cases 512_normal --out "$OUTD/smoke_512n.json"
echo "smoke 512n rc=$? $(ts)"
echo "--- tracy on $(ts) ---";  tracy_arm on ""
echo "--- tracy off $(ts) ---"; tracy_arm off "$OFF_LEVERS"
echo "--- smokes 507_normal,512_fast $(ts) ---"
timeout 1800 env PYTHONPATH=$WT $PYW perf/bzx_dit_grid/verify_suite.py smokes --cases 507_normal,512_fast --out "$OUTD/smoke_rest.json"
echo "smoke rest rc=$? $(ts)"
python3 $BOOK rm bzx-dit-grid
date -u +%FT%TZ > "$OUTD/P150_DONE"
echo "=== P150 TRACY DONE $(ts) ==="
