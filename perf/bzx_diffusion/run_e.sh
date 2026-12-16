#!/bin/bash
# Does the diffusion trace still pay on BH normal at 512? Paired trace on/off in ONE process
# (--ab-trace flips structure_module._diffusion_trace per arm). Card 2, benchlocked.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-hoist
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-hoist
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
while pgrep -f "bzx_diffusion/opcount.py" > /dev/null; do sleep 15; done
$BL bzx-diffusion-hoist -- $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --ab-trace --repeat 4 --label trpay \
  --out perf/bzx_diffusion/out/trace_pay.json
echo "rc=$?"
