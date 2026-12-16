#!/bin/bash
# The stack the trace-pays reading unlocks: dit_shoist + adaln_at + dit_cond_steps, untraced
# (dit_cond_steps is unreachable on the traced path, and the trace itself reads -0.048 s).
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-hoist
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-hoist
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
$BL bzx-diffusion-hoist -- $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --no-trace --ab-lever dit_shoist,adaln_at,dit_cond_steps --repeat 5 --label dstack \
  --out perf/bzx_diffusion/out/stack_ab.json
echo "rc=$?"
