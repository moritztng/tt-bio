#!/bin/bash
# Guarded leg for bzg-b8-firstblock: leg.sh NAME CHIP CORES ARGS...  guard before and every 5 min,
# chip flock, OMP=2, taskset. Mirrors bzg-census-b8/leg.sh.
R=/home/ttuser/bzg/bzg-b8-firstblock; G=/home/ttuser/bzg/census/guard.sh; NAME=$1; CHIP=$2; CORES=$3; shift 3
L=$R/out/$NAME.log; S=$R/out/$NAME.status
g=$(bash $G) || { echo "$g" > $R/ALERT; echo "refused: $g" > $S; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
export TT_METAL_CACHE=$R/metal-cache PATH=/home/ttuser/bzg/env/bin:$PATH
cd $R/tt-bio
echo "start $(date -u +%FT%TZ) chip=$CHIP cores=$CORES args=$*" > $S
setsid flock /tmp/bzg-chip-$CHIP.lock taskset -c $CORES timeout 3600 python3 perf/bzg_firstblock/firstblock.py "$@" > $L 2>&1 < /dev/null & J=$!
echo "pid $J" >> $S
while kill -0 $J 2>/dev/null; do
  for i in $(seq 60); do sleep 5; kill -0 $J 2>/dev/null || break; done
  kill -0 $J 2>/dev/null || break
  g=$(bash $G) || { echo "$(date -u +%FT%TZ) $g" >> $R/ALERT; kill -INT -$J; sleep 20; kill -9 -$J 2>/dev/null; echo "killed-foreign $(date -u +%FT%TZ)" >> $S; exit 4; }
done
wait $J; echo "rc=$? end $(date -u +%FT%TZ)" >> $S
