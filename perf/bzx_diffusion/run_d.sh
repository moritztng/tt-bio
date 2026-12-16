#!/bin/bash
# D2 grounding: how many ttnn programs does one diffusion step launch, and where. Card 2.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-hoist
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-hoist
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
$BL bzx-diffusion-hoist -- $PY perf/bzx_diffusion/opcount.py --tree "$WT" --size 512 --target cdk2x2 \
  --steps 4 --count-step 2 --out perf/bzx_diffusion/out/opcount.json
echo "rc=$?"
