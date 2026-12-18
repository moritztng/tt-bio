#!/bin/bash
set -u
WT=/home/ttuser/.coworker/wt/bzx-dit-fuse
cd "$WT" || exit 1
export TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bzx-dit-fuse
PY=/home/ttuser/tt-bio-dev/env/bin/python
OUTD="$WT/perf/bzx_ditfuse/out/final_bench"
mkdir -p "$OUTD"

load1=$(cut -d" " -f1 /proc/loadavg)
echo "=== chain3_inner start $(date -u +%FT%TZ) head=$(git rev-parse --short HEAD) loadavg=$(cut -d" " -f1-3 /proc/loadavg) ==="
if ! awk -v l="$load1" "BEGIN{exit !(l+0 <= 3.0)}"; then
  echo "ABORT: loadavg=$load1 > 3.0 after benchlock wait; refusing contaminated measurement"
  exit 76
fi

echo "=== STEP 0: main page-cell re-time (origin/main 901ce25a1, n=6 traced) $(date -u +%FT%TZ) ==="
timeout 1200 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --repeat 6 --label retime_main901_n6 \
  --out "$OUTD/retime_main901_n6.json"
echo "rc=$? retime_main901_n6 $(date -u +%FT%TZ)"

echo "=== STEP 2a: Lever 1 dit_gres_m2,dit_act_l1_tok (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 1800 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok" --repeat 7 --label tr_lever1_m2_l1_n7 \
  --out "$OUTD/tr_lever1_m2_l1_n7.json"
echo "rc=$? tr_lever1_m2_l1_n7 $(date -u +%FT%TZ)"

echo "=== STEP 2b: Lever 3 dit_cond_l1_b1 G=8 1D mcast (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 1800 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_cond_l1_b1" --repeat 7 --label tr_lever3_cond_l1_g8_n7 \
  --out "$OUTD/tr_lever3_cond_l1_g8_n7.json"
echo "rc=$? tr_lever3_cond_l1_g8_n7 $(date -u +%FT%TZ)"

echo "=== STEP 2c: Stack 1+3 dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1 (n=7 traced ABBA) $(date -u +%FT%TZ) ==="
timeout 1800 $PY perf/of3_4xpd/xmodel_ab.py --model boltz2 --tree "$WT" --size 512 \
  --target cdk2x2 --trace --ab-lever "dit_gres_m2,dit_act_l1_tok,dit_cond_l1_b1" --repeat 7 --label tr_stack_13_g8_n7 \
  --out "$OUTD/tr_stack_13_g8_n7.json"
echo "rc=$? tr_stack_13_g8_n7 $(date -u +%FT%TZ)"

echo "=== benchlocked timing block done $(date -u +%FT%TZ) ==="
