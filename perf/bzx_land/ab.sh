#!/bin/bash
# bzx-land-s14: the landing A/B. ON arm = this branch's Blackhole normal default (S1+S4 in), OFF arm = the
# same default with the four levers removed, i.e. current main. Traced (shipped default), warm, instrument
# off, 4 ABBA pairs, under benchlock, AICLK sampled during every fold. CIFs of both arms land next to the
# json for the page-cell parity read.
set -u
export BENCHLOCK_WAIT_S=${BENCHLOCK_WAIT_S:-21600}
WT=/home/ttuser/.coworker/wt/bzx-land-s14
OUT=$WT/perf/bzx_land/out
CARD=${CARD:-0}
REPEAT=${REPEAT:-4}
TAG=${TAG:-s14}
mkdir -p "$OUT/$TAG"
cd "$WT" || exit 1
echo "$(date -u +%FT%TZ) start $TAG card=$CARD repeat=$REPEAT"
TT_VISIBLE_DEVICES=$CARD TT_BIO_LEASE_CARDS=$CARD TT_BIO_LEASE_HOLDER=worker:bzx-land-s14 \
  /home/ttuser/.coworker/scripts/benchlock.sh bzx-land-s14 -- \
  timeout 5400 /home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py \
    --model boltz2 --tree "$WT" --size 512 --trace --repeat "$REPEAT" \
    --ab-lever trimul_t1,ws_l1dest,dit_shoist,adaln_at \
    --label "$TAG" --out "$OUT/$TAG/$TAG.json"
echo "$(date -u +%FT%TZ) end $TAG rc=$?"
