#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh

echo "=== STEP 0: main page-cell re-time (n=5 traced) $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
$BL worker:bzx-dit-fuse -- timeout 3600 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --repeat 5 --label retime_main_n5 \
  --out "perf/bzx_ditfuse/out/retime_main_n5/retime.json"
echo "rc=$? retime_main_n5 $(date -u +%FT%TZ)"

echo "=== STEP 2 Lever 1: dit_gres_m2,dit_act_l1_tok (n=6 traced ABBA) $(date -u +%FT%TZ) ==="
$BL worker:bzx-dit-fuse -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok" --repeat 6 --label tr_lever1_m2_l1_n6 \
  --out "perf/bzx_ditfuse/out/tr_lever1_m2_l1_n6/ab.json"
echo "rc=$? tr_lever1_m2_l1_n6 $(date -u +%FT%TZ)"

echo "chain1 done $(date -u +%FT%TZ)"
