#!/usr/bin/env bash
# bxf-of3: re-price dit_shoist on TODAY's main (law 1219F: the bar is a multiplier on the baseline
# cell, and the denominator moved 1.12x since 287dc05c5). Tree = origin/main 8caf0b1df + the two
# engine hunks that make the lever runnable (90120a2c5, branch wk/bxf-of3-shoist).
# The 12-18 pricing (-0.103 s fast / -0.104 s normal) was taken on a tree 199 commits older.
# Page cell, warm median of 4, ABBA, in-fold AICLK. Normal mode needs the dit_s16 -> dit_fuse swap
# before the hoist can build on its float32 DiT.
# LAW 1219E: this launches 2 lanes, so each caps its host pools at 64 // (registered lanes).
# Usage: of3_sh1219.sh <chip> <fast|normal> <threads>
set -u
CHIP=$1 MODE=$2 TH=${3:-32}
T=/home/ttuser/bxf/of3-trees/90120a2c5
PY=/home/ttuser/bzg/env/bin/python3
O=/home/ttuser/bxf/artifacts/sh1219; mkdir -p $O; L=$O/c$CHIP-$MODE.log
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=/home/ttuser/bxf/.metal-cache-sh-c$CHIP PYTHONPATH=$T
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH NUMEXPR_NUM_THREADS=$TH
F=""; [ "$MODE" = fast ] && F=--fast
# fast: the DiT is already bfloat16 and fuse builds, so the hoist arms alone.
# normal: dit_s16 blocks fuse (s16 is None is required), so it has to come off for the hoist to exist.
if [ "$MODE" = fast ]; then LV="+dit_shoist"; else LV="+dit_shoist+dit_fuse-dit_s16"; fi
cd $T
{
echo "$(date -u +%FT%TZ) chip $CHIP $MODE tree $(git rev-parse --short HEAD) threads $TH load $(cut -d' ' -f1-3 /proc/loadavg)"
TT_BIO_LEVERS="$LV" timeout 1200 $PY $T/perf/bxf_of3/shoist_reach.py --tree $T $F \
    --out $O/${MODE:0:1}-reach.json > $O/${MODE:0:1}-reach.log 2>&1
echo "$(date -u +%FT%TZ) reach rc=$? $(grep -h REACH $O/${MODE:0:1}-reach.log | cut -c1-300)"
for leg in base1 sh1 sh2 base2; do
  case $leg in sh*) A="$LV";; *) A="";; esac
  tag=${MODE:0:1}-$leg
  echo "$(date -u +%FT%TZ) start $tag levers='$A'"
  TT_BIO_LEVERS="$A" timeout 1800 $PY $T/perf/bxf_of3/hostprof.py --tree $T --repeat 4 $F \
      --label $tag --out $O/$tag.json > $O/$tag.log 2>&1
  echo "$(date -u +%FT%TZ) end $tag rc=$? $(grep -h MEDIAN $O/$tag.log | cut -c1-200)"
done
echo "$(date -u +%FT%TZ) SH1219 LANE DONE load $(cut -d' ' -f1-3 /proc/loadavg)"
} >> $L 2>&1
