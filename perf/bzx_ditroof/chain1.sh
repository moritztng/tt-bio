#!/bin/bash
# bzx-dit-roof chain1 (card 2): traced ABBA of D3b = dit_sig_bf16 (the hoist's two separate sigmoid passes as
# sig_bf16, bit-identical to ttnn.sigmoid on every bf16 input) against main's BH normal default, page cell.
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-roof
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-roof
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
SPEC=dit_sig_bf16
TAG=tr_d3b_sigbf16_n8
echo "=== A/B $SPEC traced $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
$BL worker:bzx-dit-roof -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 8 --label "$TAG" \
  --out "perf/bzx_ditroof/out/$TAG/ab.json"
echo "rc=$? $(date -u +%FT%TZ)"
