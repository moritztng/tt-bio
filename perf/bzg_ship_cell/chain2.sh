#!/bin/bash
# bzg-ship-cell chain 2 on Galaxy .33: time the ship stack against the main77 base (CELL-MAIN77's tree), ABBA on
# every chip, with the arm order flipped between neighbouring chips so each time slot runs both arms side by side
# and host load lands on both. Chips 18-21 time ship at 16 folds per call (two diffusion lanes, the width users get
# with diff_lanes); chips 22, 23, 25 time ship at B=8, which prices the stack without lanes. Base is B=8 everywhere.
# Run with setsid; it never waits on a human. Summary: perf/bzg_ship_cell/read_cells.py $R/cell2.
set -u
R=/home/ttuser/bzg/bzg-ship-cell
. $R/ship/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
SHIP=$R/ship/perf/bzg_cell1/run.sh
BASE=/home/ttuser/bzg/bzg-census-main77/tt-bio/perf/bzg_cell1/run.sh
log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e $R/STOPPED2 ] && echo yes; }
mkdir -p $R/cell2 $R/out

cell() {   # cell <chip> <arm> <name> <run.sh> <args...>; metal cache per (chip, arm), seeded warm from chain 1
  local c=$1 arm=$2 name=$3 sh=$4 d; shift 4
  d=$R/cell2/c$c-$arm; mkdir -p $d
  [ -d $d/metal-cache ] || cp -a $R/cell/c25-$arm/metal-cache $d/metal-cache
  BZG_DIR=$d DURATION_S=${DUR:-300} TIMING_LOCK_MODE=sh timeout 2700 bash "$sh" "$name" "$c" "$@" \
    >> $R/out/cell2.log 2>&1; log "cell $name c$c rc=$?"
}
timer() {  # timer <chip> <ship width> <first arm>: two ABBA pairs
  local c=$1 w=$2 p a ord=("ship base" "base ship")
  [ $3 = base ] && ord=("base ship" "ship base")
  for p in 1 2; do
    for a in ${ord[p-1]}; do
      [ -n "$(stopped)" ] && return 3
      if [ $a = ship ]; then cell $c ship ship_w${w}_c${c}_p$p "$SHIP" --width $w
      else cell $c base base_w8_c${c}_p$p "$BASE" --width 8; fi
    done
  done
}
guard() { while sleep 300; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/STOPPED2
  pkill -INT -f "cell1.py.*--work-dir $R/cell2"; sleep 30; pkill -KILL -f "cell1.py.*--work-dir $R/cell2"; return; }
  done; }

why=$(foreign) && { log "refused: $why"; exit 3; }
log "chain2 start tree=$(cat $R/TREE 2>/dev/null)"
guard & G=$!
timer 18 16 ship > $R/out/t2_c18.log 2>&1 &
timer 19 16 base > $R/out/t2_c19.log 2>&1 &
timer 20 16 ship > $R/out/t2_c20.log 2>&1 &
timer 21 16 base > $R/out/t2_c21.log 2>&1 &
timer 22 8  ship > $R/out/t2_c22.log 2>&1 &
timer 23 8  base > $R/out/t2_c23.log 2>&1 &
timer 25 8  ship > $R/out/t2_c25.log 2>&1 &
wait $(jobs -p | grep -v "^$G$")
kill $G 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED"; exit 3; }
python3 $R/ship/perf/bzg_ship_cell/read_cells.py $R/cell2 > $R/cell2/summary.txt 2>&1
cat $R/cell2/summary.txt
log "CHAIN2 DONE"
