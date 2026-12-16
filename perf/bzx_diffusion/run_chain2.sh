#!/bin/bash
# Row D2, second pass: the 4-pair P1+P2 A/B median (-0.076 s) sat on a +0.521 s first pair, so re-run it with
# 8 pairs, then apply the P3 gate (<= -0.139 s) to the tighter median.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT"
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse
SPEC=dit_gres,dit_shard,dit_fc123g
TAG=tr8_dit_gres_dit_shard_dit_fc123g
$BL bzx-diffusion-fuse -- timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 8 --label "$TAG" --out "$OUT/$TAG/ab.json"
echo "P1P2 8-pair rc=$? $(date -u +%FT%TZ)"
D=$($PY -c "import json;print(json.load(open(\"$OUT/$TAG/ab.json\"))[\"ab_lever_s\"][\"median_delta\"])" 2>/dev/null)
echo "P1+P2 8-pair median delta: ${D:-none}"
if [ -z "$D" ] || ! $PY -c "import sys;sys.exit(0 if float(\"$D\") <= -0.139 else 1)"; then
  echo "P3 gate: NOT run (P1+P2 under 0.65 of the program-priced prediction)"; exit 0
fi
echo "P3 gate: run"
timeout 1500 $PY perf/bzx_diffusion/opcount.py --tree "$WT" --steps 4 \
  --add-levers dit_gres,dit_shard,dit_fc123g,atom_mod --out $OUT/opcount_p123.json > $OUT/opcount_p123.log 2>&1
echo "opcount p123 rc=$? $(date -u +%FT%TZ)"
TAG3=tr_p123
$BL bzx-diffusion-fuse -- timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever dit_gres,dit_shard,dit_fc123g,atom_mod --repeat 6 --label "$TAG3" \
  --out "$OUT/$TAG3/ab.json"
echo "P123 rc=$? $(date -u +%FT%TZ)"
