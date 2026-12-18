#!/bin/bash
# bzx-dit-roof chain4 (card 0): clean benchlocked traced ABBA n=6 on cdk2x2_512 against main BH normal:
#  1. dit_qsplit,dit_sdpa_rd (SDPA-ZONE): q=128 at B=1 + NO_Q_SUBBLOCK_PUSH + READER_BARRIER_T=8 on L1 QKV.
#  2. dit_sig_cons,dit_sig_bf16 (D3b): AdaLN hoist sigmoid in ln_split(sig_w=True) + o_op in sig_bf16.
#  3. dit_qsplit,dit_sdpa_rd,dit_sig_cons,dit_sig_bf16 (full bit-exact stack).
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-roof
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzx-dit-roof
PY=/home/ttuser/tt-bio-dev/env/bin/python
BL=/home/ttuser/.coworker/scripts/benchlock.sh
for PAIR in \
  "sdpa_zone_clean:dit_qsplit,dit_sdpa_rd" \
  "d3b_cons_clean:dit_sig_cons,dit_sig_bf16" \
  "ditroof_stack:dit_qsplit,dit_sdpa_rd,dit_sig_cons,dit_sig_bf16"; do
  NAME=${PAIR%%:*}
  SPEC=${PAIR#*:}
  TAG=tr_${NAME}_n6
  echo "=== A/B $SPEC traced $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
  $BL worker:bzx-dit-roof -- timeout 5400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "$SPEC" --repeat 6 --label "$TAG" \
    --out "perf/bzx_ditroof/out/$TAG/ab.json"
  echo "rc=$? $SPEC $(date -u +%FT%TZ)"
done
echo "chain4 done $(date -u +%FT%TZ)"
