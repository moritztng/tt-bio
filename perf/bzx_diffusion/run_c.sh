#!/bin/bash
# D1/D2 on the TRACED path (--trace), which is what the CLI serves on Blackhole. Card 2.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-hoist
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-hoist
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
while pgrep -f "run_b.sh" > /dev/null; do sleep 15; done
for SPEC in dit_shoist dit_shoist,adaln_at; do
  TAG=tr_$(echo "$SPEC" | tr "," "_")
  echo "=== A/B $SPEC (diffusion trace ON both arms) ==="
  $BL bzx-diffusion-hoist -- $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 4 --label "$TAG" \
    --out "perf/bzx_diffusion/out/ab_$TAG.json"
  echo "rc=$? spec=$SPEC"
done
