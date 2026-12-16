#!/bin/bash
# bzg-triatt-flow: one guarded op probe on one of our chips (16-23) on .33.
# usage: op.sh CHIP CORE TAG -- <python args...>
set -u
ROW=/home/ttuser/bzg/bzg-triatt-flow; T=$ROW/tt-bio; O=$ROW/out; mkdir -p $O
CHIP=$1; CORE=$2; TAG=$3; shift 3; [ "${1:-}" = -- ] && shift
g=$(bash $T/perf/bzg_triatt/guard.sh) || { echo "$(date -u +%FT%TZ) $g" >> $O/ALERT; echo refused; exit 3; }
exec 9>/tmp/bzg-chip-$CHIP.lock; flock 9
PATH=/home/ttuser/bzg/env/bin:$PATH timeout 300 tt-smi -r $CHIP > $O/${TAG}_reset.log 2>&1
cd $T
echo "start $(date -u +%FT%TZ) chip=$CHIP load=$(cut -d' ' -f1-3 /proc/loadavg)" > $O/$TAG.status
setsid taskset -c $CORE,$((CORE+32)) env TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP \
    TT_BIO_LEASE_HOLDER=worker:bzg-triatt-flow TT_METAL_CACHE=$ROW/mcache/c$CHIP \
    TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_NUM_THREADS=2 \
  timeout 3600 /home/ttuser/bzg/env/bin/python "$@" > $O/$TAG.log 2>&1 < /dev/null & J=$!
while kill -0 $J 2>/dev/null; do
  for i in $(seq 60); do sleep 5; kill -0 $J 2>/dev/null || break; done
  kill -0 $J 2>/dev/null || break
  echo "$(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg)" >> $O/$TAG.status
  g=$(bash $T/perf/bzg_triatt/guard.sh) || { echo "$(date -u +%FT%TZ) $g" >> $O/ALERT; kill -INT -$J; sleep 20
      kill -9 -$J 2>/dev/null; echo "killed-foreign $(date -u +%FT%TZ)" >> $O/$TAG.status; exit 4; }
done
wait $J; echo "rc=$? end $(date -u +%FT%TZ)" >> $O/$TAG.status
