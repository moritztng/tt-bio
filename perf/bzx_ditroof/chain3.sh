#!/bin/bash
# bzx-dit-roof chain3 (card 0): clean benchlocked traced ABBA n=8 on cdk2x2_512 against main BH normal:
#  1. dit_qsplit,dit_sdpa_rd (SDPA-ZONE): 128-row q chunks where rows(128)<rows(256) (B=1, zero B=5/B=8 regression)
#     plus NO_Q_SUBBLOCK_PUSH + READER_BARRIER_T=8 for L1 QKV (80.05 -> 43.00 us traced, bit-exact).
#  2. dit_sig_bf16 (D3b): clean re-run of sig_bf16 hoist sigmoid (prior run was co-tenanted after 900s benchlock timeout).
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-roof
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-dit-roof
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
for PAIR in "sdpa_zone:dit_qsplit,dit_sdpa_rd" "dit_sig_bf16_clean:dit_sig_bf16"; do
  NAME=${PAIR%%:*}
  SPEC=${PAIR#*:}
  TAG=tr_${NAME}_n8
  echo "=== A/B $SPEC traced $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
  $BL worker:bzx-dit-roof -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 8 --label "$TAG" \
    --out "perf/bzx_ditroof/out/$TAG/ab.json"
  echo "rc=$? $SPEC $(date -u +%FT%TZ)"
done
echo "chain3 done $(date -u +%FT%TZ)"
