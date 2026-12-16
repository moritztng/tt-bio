#!/bin/bash
# Row D2 chain: wait for the P1+P2 traced A/B, then (only if it realises >= 0.65 of 144 programs x 1.48 ms = 0.213 s,
# i.e. a median at or below -0.139 s) count P3's programs and A/B the whole P1+P2+P3 stack, traced, benchlocked.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT"
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
while pgrep -f "run_fuse.sh dit_gres,dit_shard,dit_fc123g" > /dev/null; do sleep 20; done
D=$($PY -c "import json;print(json.load(open('$OUT/tr_dit_gres_dit_shard_dit_fc123g/ab.json'))['ab_lever_s']['median_delta'])" 2>/dev/null)
echo "P1+P2 median delta: ${D:-none} $(date -u +%FT%TZ)"
if [ -z "$D" ] || ! $PY -c "import sys;sys.exit(0 if float('$D') <= -0.139 else 1)"; then
  echo "P3 gate: NOT run (P1+P2 below 0.65 of the program-priced prediction, or no result)"; exit 0
fi
echo "P3 gate: run"
TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse timeout 1500 \
  $PY perf/bzx_diffusion/opcount.py --tree "$WT" --steps 4 --add-levers dit_gres,dit_shard,dit_fc123g,atom_mod \
  --out $OUT/opcount_p123.json > $OUT/opcount_p123.log 2>&1
echo "opcount p123 rc=$? $(date -u +%FT%TZ)"
perf/bzx_diffusion/run_fuse.sh "dit_gres,dit_shard,dit_fc123g,atom_mod"
