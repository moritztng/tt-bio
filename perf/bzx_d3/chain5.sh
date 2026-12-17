#!/bin/bash
# bzx-diffusion-d3 chain5: L3 op probe of the atom DiT linears on idle sibling card 1 (synced op bench, not a fold timing).
set -u
cd /home/ttuser/.coworker/wt/bzx-diffusion-d3 || exit 1
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=0,1 TT_BIO_LEASE_HOLDER=worker:bzx-diffusion-d3
echo "=== atomlin $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) load $(cut -d\" \" -f1-3 /proc/loadavg) ==="
timeout 900 /home/ttuser/tt-bio-dev/env/bin/python perf/bzx_d3/atomlin.py --node 1 --out perf/bzx_d3/out/atomlin.json
echo "rc=$? $(date -u +%FT%TZ)"
