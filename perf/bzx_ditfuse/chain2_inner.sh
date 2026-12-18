#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
PY=/home/ttuser/tt-bio-dev/env/bin/python

echo "=== STEP 0: main page-cell re-time (n=5 traced) $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD) ==="
timeout 1800 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --repeat 5 --label retime_main_n5 \
  --out "perf/bzx_ditfuse/out/retime_main_n5/retime.json"
echo "rc=$? retime_main_n5 $(date -u +%FT%TZ)"

echo "=== STEP 2 Lever 1: dit_gres_m2,dit_act_l1_tok (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok" --repeat 7 --label tr_lever1_m2_l1_n7 \
  --out "perf/bzx_ditfuse/out/tr_lever1_m2_l1_n7/ab.json"
echo "rc=$? tr_lever1_m2_l1_n7 $(date -u +%FT%TZ)"

echo "=== STEP 2 Lever 3: dit_cond_l1_b1 (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_cond_l1_b1" --repeat 7 --label tr_lever3_cond_l1_n7 \
  --out "perf/bzx_ditfuse/out/tr_lever3_cond_l1_n7/ab.json"
echo "rc=$? tr_lever3_cond_l1_n7 $(date -u +%FT%TZ)"

echo "=== STEP 2 Stack 1+3: dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1 (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1" --repeat 7 --label tr_stack_13_n7 \
  --out "perf/bzx_ditfuse/out/tr_stack_13_n7/ab.json"
echo "rc=$? tr_stack_13_n7 $(date -u +%FT%TZ)"

echo "=== STEP 2 Lever 2 parity + microbench: dit_sdpa_gate $(date -u +%FT%TZ) ==="
timeout 600 $PY -m pytest -q tests/test_dit_sdpa_gate.py
rc_t2=$?
echo "rc=$rc_t2 test_dit_sdpa_gate $(date -u +%FT%TZ)"
if [ "$rc_t2" -eq 0 ]; then
  timeout 600 $PY perf/bzx_ditfuse/probe_dit_sdpa_gate.py
  echo "rc=$? probe_dit_sdpa_gate $(date -u +%FT%TZ)"

  echo "=== STEP 2 Lever 2 ABBA: dit_sdpa_gate (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
  timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "dit_sdpa_gate" --repeat 7 --label tr_lever2_sdpa_gate_n7 \
    --out "perf/bzx_ditfuse/out/tr_lever2_sdpa_gate_n7/ab.json"
  echo "rc=$? tr_lever2_sdpa_gate_n7 $(date -u +%FT%TZ)"

  echo "=== STEP 2 Stack 1+2+3: dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1,dit_sdpa_gate (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
  timeout 2400 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
    --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1,dit_sdpa_gate" --repeat 7 --label tr_stack_123_n7 \
    --out "perf/bzx_ditfuse/out/tr_stack_123_n7/ab.json"
  echo "rc=$? tr_stack_123_n7 $(date -u +%FT%TZ)"
fi

echo "chain2_inner done $(date -u +%FT%TZ)"
