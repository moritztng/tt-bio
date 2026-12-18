#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: one-lever-at-a-time screen of the Blackhole levers Boltz-2 serves and OpenFold3 does
# NOT, on the page cell (512-aa cdk2x2, 160 W, in-fold AICLK). The fold is device-bound now (of3_trunk_trace
# removes 0.45 s of main-thread CPU for 0 s of wall), so the screen is looking for device math, not host work.
# Each arm: its own process, cold + 2 warm folds, median wall + pLDDT + AICLK. pLDDT on this fixture is
# deterministic per arm (5/5 identical reps, two processes), so a pLDDT move PROVES the lever fired and a
# pLDDT that equals base means it declined or is bit-exact. A base arm runs first, in the middle and last, so
# drift is visible. Guarded before every arm.
# Usage: of3_glx33_scr.sh <chip> <fast|normal> <armfile> [outdir]   (armfile lines: "<name> <levers>", base = empty)
set -u
CHIP=$1 MODE=$2 ARMS=$3
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/${4:-glx33scr}; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $MODE arms $ARMS tree $(git rev-parse --short HEAD)" >> $L
while read -r name levers; do
  [ -z "$name" ] && continue
  case $name in \#*) continue;; esac
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  tag=${MODE:0:1}_${name}_c$CHIP
  TT_BIO_LEVERS="$levers" timeout 900 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 2 $F --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?
  pl=$($PY -c "import json;d=json.load(open('$O/$tag.json'));print(d['folds'][-1]['plddt'] if d.get('folds') else '')" 2>/dev/null)
  echo "$(date -u +%FT%TZ) $tag rc=$rc levers='$levers' $(grep -h MEDIAN $O/$tag.log | cut -c1-140) plddt=$pl" >> $L
done < $ARMS
echo "$(date -u +%FT%TZ) SCR LANE DONE" >> $L
