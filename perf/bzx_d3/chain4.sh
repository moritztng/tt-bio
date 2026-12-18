#!/bin/bash
# bzx-diffusion-d3 chain4: D3a op bench (fc12g 8x8 vs padded 10x8) on card 2, after chain3 frees the card.
set -u
WT=/home/ttuser/.coworker/wt/bzx-diffusion-d3
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-d3
PY=/home/ttuser/tt-bio-dev/env/bin/python
while kill -0 3066613 2>/dev/null; do sleep 30; done
echo "=== fc12g_grid $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) load $(cut -d' ' -f1-3 /proc/loadavg) ==="
timeout 900 $PY perf/bzx_d3/fc12g_grid.py --out perf/bzx_d3/out/fc12g_grid.json
echo "rc=$? $(date -u +%FT%TZ)"
