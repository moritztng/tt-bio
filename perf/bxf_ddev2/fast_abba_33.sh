#!/usr/bin/env bash
# bxf-ddev2 on BH Galaxy .33 (160 W): paired ABBA pricing of OpenDDE v2 --fast on rebased origin/main (43b7a3571b).
# Arms: fastbase (shipped --fast), fastnk_b8 (+26 BH normal kernels), fastnk_b8_ws (+trimul_t1_wstream), pre_c512 (-trimul_t1_c512).
# Usage: fast_abba_33.sh <chip> "<arm1> <arm2> ..."
set -u
CHIP=$1
shift
ARMS="$*"
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/fast_abba
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1
FASTNK_B8="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2"
LOG="$OUT/c${CHIP}.log"
idx=0
for arm in $ARMS; do
  idx=$((idx + 1))
  case "$arm" in
    fastbase)     SPEC="fastbase:fast" ;;
    fastnk_b8)    SPEC="fastnk_b8:fast:L=$FASTNK_B8" ;;
    fastnk_b8_ws) SPEC="fastnk_b8_ws:fast:L=$FASTNK_B8+trimul_t1_wstream" ;;
    pre_c512)     SPEC="pre_c512:fast:L=-trimul_t1_c512" ;;
    *) echo "unknown arm: $arm" >> "$LOG"; exit 2 ;;
  esac
  TAG="leg${idx}_${arm}"
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP tag=$TAG sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  timeout 1800 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/c${CHIP}_${TAG}" --chip "$CHIP" \
      --arm "$SPEC" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
  rc=$?
  echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$TAG ===" >> "$LOG"
done
echo "=== DONE $(date -u +%FT%TZ) chip=$CHIP ===" >> "$LOG"
