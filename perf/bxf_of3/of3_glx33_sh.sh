#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: page cell (512-aa cdk2x2, warm median of 4, in-fold AICLK, 160 W) of the new default
# sets with and without dit_shoist, the last OpenFold3-read lever armed in NEITHER Blackhole set. It turns the
# 144 per-step s-path linears into 3 wide ones (0.48 s of device time on a p150a Boltz-2 fold, cen68); it crashed
# OpenFold3 until a752aec68 and has never been timed here. A reach probe runs first, so a null wall is read as a
# null LEVER and not as a lever that never fired. ABBA processes, guarded between legs.
# Usage: of3_glx33_sh.sh <chip> <fast|normal>
set -u
CHIP=$1 MODE=$2
WT=/home/ttuser/bxf/bxf-of3; PY=/home/ttuser/bzg/env/bin/python3; GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33sh; mkdir -p $O; L=$O/c$CHIP.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
F=""; [ $MODE = fast ] && F=--fast
cd $WT
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git rev-parse --short HEAD)" >> $L

guard_or_stop() {
  local g; g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  return 0
}

guard_or_stop
TT_BIO_LEVERS="+dit_shoist" timeout 900 $PY perf/bxf_of3/shoist_reach.py --tree $WT $F \
    --out $O/${MODE:0:1}_reach_c$CHIP.json > $O/${MODE:0:1}_reach_c$CHIP.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) reach rc=$rc $(grep -h REACH $O/${MODE:0:1}_reach_c$CHIP.log | cut -c1-300)" >> $L

for leg in base1 sh1 sh2 base2; do
  guard_or_stop
  case $leg in sh*) LV="+dit_shoist";; *) LV="";; esac
  tag=${MODE:0:1}_${leg}_c$CHIP
  echo "$(date -u +%FT%TZ) start $tag" >> $L
  TT_BIO_LEVERS="$LV" timeout 1500 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 4 $F --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc $(grep -h MEDIAN $O/$tag.log | cut -c1-160)" >> $L
done
echo "$(date -u +%FT%TZ) SH LANE DONE" >> $L
