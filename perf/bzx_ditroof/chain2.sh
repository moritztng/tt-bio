#!/bin/bash
# bzx-dit-roof chain2 (card 2): traced ABBA n=8 on the page cell against main's BH normal, one lever at a time:
#  1. dit_q128 (SDPA-ZONE): the token SDPA at one sample takes 128-row q chunks (64 busy cores of 110 instead of 32).
#     Bit-identical digest, traced call 79.45 -> 48.87 us (out/sdpa_q_trace.json).
#  2. dit_sig_bf16 (D3b): the hoist's two separate sigmoid passes as sig_bf16 (bit-identical on all bf16 inputs).
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-roof
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-roof
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
for SPEC in dit_q128 dit_sig_bf16; do
  TAG=tr_${SPEC}_n8
  echo "=== A/B $SPEC traced $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
  $BL worker:bzx-dit-roof -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 8 --label "$TAG" \
    --out "perf/bzx_ditroof/out/$TAG/ab.json"
  echo "rc=$? $SPEC $(date -u +%FT%TZ)"
done
echo "chain2 done $(date -u +%FT%TZ)"
