#!/usr/bin/env bash
# bxf-ddev2 pass 3 replicate (counterbalanced BAAB) on BH Galaxy .33 (160 W): L3 screen of the untried triatt / pair / transition levers on
# top of the pass-2 STACK, which is the current candidate. Paired ABBA per chip, base bracketed on both
# ends, so a lever is priced in the same session and load environment as its own base.
# Usage: fast_pass3b_33.sh <chip> <tag> <extra-lever-spec, e.g. +triatt_hifi2>
set -u
CHIP=$1 TAG=$2 EXTRA=$3
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/pass3b
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1

WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
APB="+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
STACK="${WS}+triatt_lofi${APB}${DIT}"
LOG="$OUT/${TAG}_c${CHIP}.log"

run_one() {
  local tag=$1 lv=$2
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP tag=$tag sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  timeout 2400 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/${TAG}_c${CHIP}_${tag}" --chip "$CHIP" \
      --arm "${tag}:fast:L=${lv}" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
  rc=$?
  echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$tag ===" >> "$LOG"
}

# ABBA, base on both ends: the lever is read against a base measured in the same session.
run_one l1_cand "${STACK}${EXTRA}"
run_one l2_base "$STACK"
run_one l3_base "$STACK"
run_one l4_cand "${STACK}${EXTRA}"
