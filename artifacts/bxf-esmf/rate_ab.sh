#!/bin/bash
# bxf-esmf: the rate cell for the Blackhole candidate, under ONE benchlock acquire, qb2 chip 1.
#   bitx  = branch HEAD set (LEVERS_FAST + the bit-exact ef2_atom_rope + atom_l1)
#   stack = bitx + ws_lut2 + ws_psilu + trimul_bres_hifi2 (the three levers whose digest moves)
# ABBA with a baseline leg at each end so box drift is visible, then the other three cells on the
# set each would ship with. The 6.034 s/fold baseline this is read against was taken on this chip.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/rate2
LOG=$OUT/run.log
CHIPLOCK=/home/ttuser/spd_qb2_chip1.lock
BL=/home/ttuser/.coworker/scripts/benchlock.sh
cd "$WT" || exit 1
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-esmf
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$WT"
STACK=ws_lut2,ws_psilu,trimul_bres_hifi2

run_legs() {
  for spec in "ab-bitx-0::esmfold2-fast:fast" "ab-stack-0:$STACK:esmfold2-fast:fast" \
              "ab-stack-1:$STACK:esmfold2-fast:fast" "ab-bitx-1::esmfold2-fast:fast" \
              "cell-ff-normal::esmfold2-fast:normal" "cell-ef2-fast:$STACK:esmfold2:fast" \
              "cell-ef2-normal::esmfold2:normal"; do
    tag=${spec%%:*}; rest=${spec#*:}
    lev=${rest%%:*}; rest=${rest#*:}
    model=${rest%%:*}; mode=${rest#*:}
    [ -f "$OUT/$tag.json" ] && { echo "=== SKIP $tag ===" >> "$LOG"; continue; }
    fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
    argl=""; [ -n "$lev" ] && argl="--levers $lev"
    echo "=== LEG $(date -u +%FT%TZ) $tag model=$model mode=$mode lev=[$lev] ===" >> "$LOG"
    flock "$CHIPLOCK" timeout 1200 "$PY" perf/bxf_esmf/rate.py --model "$model" $fastflag \
      --duration-s 120 --warmup 2 $argl --label "$tag" --out "$OUT/$tag.json" >> "$LOG" 2>&1
    echo "=== LEG rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
  done
}
echo "=== rate2 start $(date -u +%FT%TZ) pid=$$ git $(git rev-parse --short HEAD) ===" >> "$LOG"
BENCHLOCK_WAIT_S=10800 "$BL" worker:bxf-esmf -- bash -c "$(declare -f run_legs); OUT=$OUT LOG=$LOG CHIPLOCK=$CHIPLOCK PY=$PY STACK=$STACK run_legs" >> "$LOG" 2>&1
echo "=== rate2 done rc=$? $(date -u +%FT%TZ) ===" >> "$LOG"
