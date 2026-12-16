#!/bin/bash
# N-chip concurrent trunk_trace A/B for bzg-host-floor, one process per chip on its own core pair, under ONE timing lock.
# Usage: n5.sh NAME "chips"   (guard before launch and every 60 s; foreign use -> kill all, ALERT)
D=/home/ttuser/bzg/census; W=/home/ttuser/bzg/bzg-host-floor; NAME=$1; CHIPS=$2; S=$W/out/$NAME.status
g=$(bash $D/guard.sh) || { echo "$g" > $W/out/ALERT; echo "refused: $g" > $S; exit 3; }
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache TT_METAL_CACHE=$W/metal-cache
export PATH=/home/ttuser/bzg/env/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TT_BIO_TRACE_REGION_MB=512 TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE=1
cd $W/tt-bio; echo "start $(date -u +%FT%TZ) chips=$CHIPS" > $S
exec 9>/tmp/bzg-timing.lock; flock -w 3600 9 || { echo "no timing lock" >> $S; exit 5; }
echo "lock $(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $S
P=""
for k in $CHIPS; do
  ( exec 8>/tmp/bzg-chip-$k.lock; flock -n 8 || exit 6
    TT_VISIBLE_DEVICES=$k setsid taskset -c $k,$((k+32)) python perf/bzg_hostfloor/floor_probe.py --tree . --warm 2 \
      --spy-folds 0 --ab-trunk-trace 2 --out $W/out/${NAME}_c$k.json > $W/out/${NAME}_c$k.log 2>&1 ) &
  P="$P $!"
done
while :; do
  alive=0; for p in $P; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break
  sleep 60
  g=$(bash $D/guard.sh) || { echo "$(date -u +%FT%TZ) $g" >> $W/out/ALERT; for p in $P; do pkill -INT -P $p; done; sleep 20; echo "killed-foreign" >> $S; exit 4; }
done
echo "end $(date -u +%FT%TZ)" >> $S
