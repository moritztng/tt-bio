#!/bin/bash
# Guarded leg for bzg-pipe-t1 on .33: leg.sh NAME CHIP SCRIPT ARGS... (SCRIPT under perf/bzg_pipet1, e.g. sweep.py)  (guard before launch and every 5 min, chip flock,
# OMP=2, taskset to the chip's core pair; the script takes /tmp/bzg-timing.lock around its timed part itself).
R=/home/ttuser/bzg/bzg-pipe-t1; G=/home/ttuser/bzg/census/guard.sh; NAME=$1; CHIP=$2; shift 2
L=$R/out/$NAME.log; S=$R/out/$NAME.status; mkdir -p $R/out
g=$(bash $G) || { echo "$g" > $R/ALERT; echo "refused: $g" > $S; exit 3; }
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache OMP_NUM_THREADS=2
export TT_METAL_CACHE=$R/metal-cache PATH=/home/ttuser/bzg/env/bin:$PATH
cd "$(dirname "$(readlink -f "$0")")/../.."
echo "start $(date -u +%FT%TZ) chip=$CHIP args=$*" > $S
setsid flock /tmp/bzg-chip-$CHIP.lock taskset -c $CHIP,$((CHIP + 32)) timeout 5400 python3 perf/bzg_pipet1/"$@" \
  --timing-lock /tmp/bzg-timing.lock --out $R/out/$NAME.json > $L 2>&1 < /dev/null & J=$!
echo "pid $J" >> $S
while kill -0 $J 2>/dev/null; do
  for i in $(seq 60); do sleep 5; kill -0 $J 2>/dev/null || break; done
  kill -0 $J 2>/dev/null || break
  g=$(bash $G) || { echo "$(date -u +%FT%TZ) $g" >> $R/ALERT; kill -INT -$J; sleep 20; kill -9 -$J 2>/dev/null; echo "killed-foreign $(date -u +%FT%TZ)" >> $S; exit 4; }
done
wait $J; echo "rc=$? end $(date -u +%FT%TZ)" >> $S
