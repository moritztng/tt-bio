#!/usr/bin/env bash
# bxf-of3 on Galaxy .33: does the SERVED fold (diffusion trace ON, no instrument) pay for launches
# or for arithmetic? Same page cell as of3_lever_ab.sh (512-aa cdk2x2, hostprof warm median of 4,
# AICLK sampled in-fold), A = 1 diffusion sample, B = S samples, legs A/B/B/A, one chip per lane.
# samplescale1219b answered this only for the eager, sync-per-op charged pass, which is
# overhead-bound by construction; this lane is the served-path read.
# Usage: of3_sampscale_traced.sh <chip> <fast|normal> <S>
set -u
CHIP=$1 MODE=$2 S=$3
WT=/home/ttuser/bxf/bxf-of3
PY=/home/ttuser/bzg/env/bin/python3
GUARD=/home/ttuser/bzg/census/guard.sh
O=$WT/artifacts/bxf-of3/sampscaletr
mkdir -p "$O"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset TT_BIO_LEVERS OF3_DIFFUSION_TRACE
mkdir -p "$TT_METAL_CACHE"
[ "$MODE" = fast ] && F=--fast || F=
L=$O/c$CHIP-$MODE-s$S.log
cd "$WT" || exit 3
echo "$(date -u +%FT%TZ) chip $CHIP $MODE S=$S tree $(git rev-parse --short HEAD)" >> "$L"
for leg in a1 b1 b2 a2; do
  g=$(bash $GUARD 2>&1 | grep FOREIGN | grep -v "user=ttuser cwd=/home/ttuser/bxf/")
  [ -n "$g" ] && { echo "$(date -u +%FT%TZ) STOP foreign: $g" >> "$L"; exit 4; }
  case $leg in a*) N=1;; *) N=$S;; esac
  tag=${MODE:0:1}_s${S}_${leg}_n${N}_c$CHIP
  echo "$(date -u +%FT%TZ) start $tag samples=$N" >> "$L"
  timeout 2400 $PY perf/bxf_of3/hostprof.py --tree "$WT" --repeat 4 $F --samples $N \
      --label "$tag" --out "$O/$tag.json" > "$O/$tag.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc" >> "$L"
done
echo "$(date -u +%FT%TZ) LANE DONE" >> "$L"
