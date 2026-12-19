#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: page cell (512-aa cdk2x2, warm median of 4, AICLK in-fold, 160 W) of the new
# OpenFold3 Blackhole default sets against the old defaults. One chip per lane, ABBA or BAAB processes.
# Guarded: bzg guard.sh before launch and between legs; stops on foreign use.
# Usage: of3_glx33_ab.sh <chip> <fast|normal> <abba|baab>
set -u
CHIP=$1 MODE=$2 ORDER=$3
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/glx33ab
mkdir -p $O
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p $TT_METAL_CACHE
TRUNK="-ref_memo,-triatt_sdpa_tail,-triatt_sdpa_f32s,-triatt_k1,-triatt_tail_t_pipe,-pair_x8t,-trimul_x8,-trimul_t1_psig,-trimul_t2_psig,-trimul_t1_hrr,-trimul_bres_bh,-opm_b8,+trimul_t2cm"
if [ $MODE = fast ]; then F=--fast; OLD="$TRUNK,-ws_lut2,-dit_hifi2"; else F=; OLD="$TRUNK,-pair_trans_pb,-ws_resid,-transition_b8,-pair_ln"; fi
[ $ORDER = abba ] && SEQ="new1 old1 old2 new2" || SEQ="old1 new1 new2 old2"
cd $WT
L=$O/c$CHIP.log
echo "$(date -u +%FT%TZ) chip $CHIP $MODE $ORDER tree $(git rev-parse --short HEAD)" >> $L
for leg in $SEQ; do
  # bzg's guard counts sibling BXF rows (ttuser, cwd under /home/ttuser/bxf) as foreign; nothing else is excused
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> $L; exit 4; }
  case $leg in new*) LV="";; *) LV="$OLD";; esac
  tag=${MODE:0:1}_${leg}_c$CHIP
  echo "$(date -u +%FT%TZ) start $tag" >> $L
  TT_BIO_LEVERS="$LV" timeout 1500 $PY perf/bxf_of3/hostprof.py --tree $WT --repeat 4 $F --label $tag \
      --out $O/$tag.json > $O/$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc" >> $L
done
echo "$(date -u +%FT%TZ) LANE DONE" >> $L
