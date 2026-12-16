#!/bin/bash
# Re-queue the P1+P2+P3 traced A/B if run_chain2.sh exits without ab.json (benchlock wait timeout).
WT=/home/ttuser/.coworker/wt/bzx-diffusion-fuse
cd "$WT"
OUT=perf/bzx_diffusion/out
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
CHAIN_PID=$1
while kill -0 "$CHAIN_PID" 2>/dev/null; do sleep 60; done
if [ -s "$OUT/tr_p123/ab.json" ]; then echo "chain landed tr_p123, nothing to do $(date -u +%FT%TZ)"; exit 0; fi
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-fuse
echo "retry P123 queued $(date -u +%FT%TZ)"
BENCHLOCK_WAIT_S=14400 $BL bzx-diffusion-fuse -- timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" \
  --size 512 --target cdk2x2 --trace --ab-lever dit_gres,dit_shard,dit_fc123g,atom_mod --repeat 6 --label tr_p123 \
  --out "$OUT/tr_p123/ab.json"
echo "retry P123 rc=$? $(date -u +%FT%TZ)"
