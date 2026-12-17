#!/bin/bash
# bzx-diffusion-d3 chain3 (card 0; n=8 rerun of chain2, which ran at load 10-23): traced ABBA of D3b' = dit_cond_grid + dit_sigf32 (the hoist's two sigmoid linears on the
# model grid, sigmoid fused on the fp32 dest via the silu_f32 overlay already in BH normal) against main's default.
# dit_sigf32 alone is a WRONG transform on Boltz-2 (ttnn's auto config leaves the sigmoid unfused and the separate
# approx-mode pass reads 0.76 max error, condmm_sig.json), so the two only ever run together.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-d3
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-d3
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
SPEC=dit_cond_grid,dit_sigf32
TAG=tr_d3b_condgrid_sigf32_n8
echo "=== A/B $SPEC traced $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
$BL worker:bzx-diffusion-d3 -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 8 --label "$TAG" \
  --out "perf/bzx_d3/out/$TAG/ab.json"
echo "rc=$? $(date -u +%FT%TZ)"
