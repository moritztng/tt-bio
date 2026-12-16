#!/bin/bash
# Diffusion-step attribution + the dit_cond_steps A/B, Boltz-2 512 page fixture, BH normal, card 2.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-hoist
cd "$WT"
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-hoist
P="tt_bio.tenstorrent:Diffusion.__call__,tt_bio.tenstorrent:Diffusion._conditioning,tt_bio.tenstorrent:Diffusion._s_to_a,tt_bio.tenstorrent:DiffusionTransformer.__call__,tt_bio.tenstorrent:DiffusionTransformerLayer.__call__"

echo "=== 1/2 attribution: untraced, 20 steps, synced phases ==="
/home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --target cdk2x2 \
  --no-trace --steps 20 --repeat 2 --phases "$P" --label condattr \
  --out perf/bzx_diffusion/out/condattr.json
echo "rc=$?"

echo "=== 2/2 A/B: dit_cond_steps on/off, untraced, shipped 200 steps, benchlocked ==="
/home/ttuser/.coworker/scripts/benchlock.sh bzx-diffusion-hoist -- \
/home/ttuser/tt-bio-dev/env/bin/python perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 --target cdk2x2 \
  --no-trace --ab-lever dit_cond_steps --repeat 4 --label condsteps \
  --out perf/bzx_diffusion/out/condsteps_ab.json
echo "rc=$?"
