#!/bin/bash
# bxf-esmf: chained behind the IL=16 accuracy grade on qb1 card 3. Screens the SIX levers that sit in
# _WH_FAST_EXTRA and have therefore never reached Blackhole, though none is arch-gated at its call site,
# plus ef2_zt_bg (the trunk pair's bf16 cast moved to a host thread, bit-exact).
# dit_shoist is deliberately absent: it clashes with atom_l1 on BH at 512 aa (hard L1 / static CB crash).
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/whextra
LOG=$OUT/run.log
WAIT_PID=${1:-}
cd "$WT" || exit 1
mkdir -p "$OUT"
echo "=== whextra chain start $(date -u +%FT%TZ) pid=$$ waiting on $WAIT_PID ===" >> "$LOG"
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done
echo "=== predecessor gone $(date -u +%FT%TZ) ===" >> "$LOG"
git fetch -q origin wk/bxf-esmf >> "$LOG" 2>&1
git merge --ff-only -q FETCH_HEAD >> "$LOG" 2>&1 || echo "=== ff declined, staying at $(git rev-parse --short HEAD) ===" >> "$LOG"
echo "=== at $(git rev-parse --short HEAD) ===" >> "$LOG"
export TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$WT"
ARMS="base0=,trunk_hifi2=+trunk_hifi2,t2fold=+trimul_t2fold,bres_b8=+trimul_bres_b8"
ARMS="$ARMS,gin_w8=+trimul_gin_w8,x8=+trimul_x8,x8_t=+trimul_x8+pair_x8t"
ARMS="$ARMS,all6=+trunk_hifi2+trimul_t2fold+trimul_bres_b8+trimul_gin_w8+trimul_x8+pair_x8t"
ARMS="$ARMS,ztbg=+ef2_zt_bg,base1="
timeout 12600 "$PY" perf/bxf_esmf/probe_arms.py --arms "$ARMS" \
  --out "$WT/artifacts/bxf-esmf/probe_whextra.json" >> "$LOG" 2>&1
echo "=== whextra rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
