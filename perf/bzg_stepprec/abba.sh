#!/bin/bash
# bzg-dit-stepprec final timing: price the chosen switch point on top of the ship stack, B=8, ABBA on 7 chips.
#
#   setsid bash abba.sh <lever>          e.g. abba.sh dit_sp750
#
# Both arms are the SAME tree (`sweep-tree`, the graded one), so the only difference between them is the lever:
# `sp` = the ship stack plus <lever>, `n0` = the ship stack exactly as served. Arm order is flipped between
# neighbouring chips, so every time slot runs both arms side by side and shared host load lands on both. Two
# pairs a chip on 7 chips = 14 paired readings, against the row's bar of 6. Each leg is a duration-timed B=8
# block run behind /tmp/bzg-timing.lock with the AICLK sampled DURING the folds, which is what makes the number
# a measurement (CHARTER clock discipline); read_cells.py quotes the clock beside every leg.
#
# Summary: perf/bzg_ship_cell/read_cells.py $R/abba sp n0
set -u
LEV=${1:?usage: abba.sh <lever>}
R=/home/ttuser/bzg/bzg-dit-stepprec; T=sweep-tree
RUN=$R/$T/perf/bzg_cell1/run.sh
SEED_CACHE=/home/ttuser/bzg/census/metal-cache
. $R/$T/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)
log() { echo "$(date -u +%FT%TZ) $*"; }
stopped() { [ -e $R/STOPPED-abba ] && echo yes; }
mkdir -p $R/abba $R/out

cell() {   # cell <chip> <arm> <name>: one duration-timed B=8 leg, metal cache per (chip, arm)
  local c=$1 arm=$2 name=$3 d=$R/abba/c$1-$2 lv=
  mkdir -p $d; [ -d $d/metal-cache ] || cp -a $SEED_CACHE $d/metal-cache 2>/dev/null || mkdir -p $d/metal-cache
  [ $arm = sp ] && lv=$LEV
  env TT_BIO_LEVERS=$lv BZG_DIR=$d DURATION_S=${DUR:-300} TIMING_LOCK_MODE=sh \
    timeout 2700 bash "$RUN" "$name" "$c" >> $R/out/abba.log 2>&1; log "cell $name c$c rc=$?"
}
timer() {  # timer <chip> <first arm>: two ABBA pairs
  local c=$1 p a ord=("sp n0" "n0 sp")
  [ $2 = n0 ] && ord=("n0 sp" "sp n0")
  for p in 1 2; do
    for a in ${ord[p-1]}; do
      [ -n "$(stopped)" ] && return 3
      cell $c $a ${a}_w8_c${c}_p$p
    done
  done
}
guard() { while sleep 300; do why=$(foreign) && { log "STOP: $why"; echo "$why" > $R/STOPPED-abba
  pkill -INT -f "cell1.py.*--work-dir $R/abba"; sleep 30; pkill -KILL -f "cell1.py.*--work-dir $R/abba"; return; }
  done; }

rm -f $R/STOPPED-abba
why=$(foreign) && { log "refused: $why"; exit 3; }
log "abba start lever=$LEV tree=$(md5sum $R/$T/tt_bio/tenstorrent.py | cut -c1-8)"
guard & G=$!
i=0
for c in 18 19 20 21 22 23 25; do
  i=$((i + 1)); [ $((i % 2)) = 1 ] && first=sp || first=n0
  timer $c $first > $R/out/abba_c$c.log 2>&1 &
done
wait $(jobs -p | grep -v "^$G$")
kill $G 2>/dev/null
[ -n "$(stopped)" ] && { log "STOPPED"; exit 3; }
python3 $R/$T/perf/bzg_ship_cell/read_cells.py $R/abba sp n0 > $R/abba/summary.txt 2>&1
cat $R/abba/summary.txt
log "ABBA DONE"
