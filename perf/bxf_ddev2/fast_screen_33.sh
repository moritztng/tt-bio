#!/usr/bin/env bash
# bxf-ddev2 on BH Galaxy .33 (160 W): screen remaining unwired origin/main levers on top of fastnk_b8_ws
# plus a sample-axis rate cell (samples 5, 8, 16) on fastnk_b8_ws vs fastbase.
# Usage: fast_screen_33.sh <chip> <scrA|scrB|scrC|scrD|rate>
set -u
CHIP=$1 MODE=$2
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/fast_screen
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
cd "$WT" || exit 1
BASE="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
LOG="$OUT/${MODE}_c${CHIP}.log"

run_one() {
  local tag=$1 spec=$2 samples=${3:-1}
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP mode=$MODE tag=$tag samples=$samples sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  timeout 2400 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/${MODE}_c${CHIP}_${tag}" --chip "$CHIP" \
      --arm "$spec" --inputs 9TH6_512 --seed 101 --warm 3 --samples "$samples" \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
  rc=$?
  echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$tag ===" >> "$LOG"
}

case "$MODE" in
  scrA)
    run_one base1    "ws_base:fast:L=$BASE"
    run_one hseed    "ws_hseed:fast:L=$BASE+ws_hsplit_seed"
    run_one t2fold   "ws_t2fold:fast:L=$BASE+trimul_t2fold"
    run_one t1b8     "ws_t1b8:fast:L=$BASE+trimul_t1b8+trimul_t1b8_il16"
    run_one allA     "ws_allA:fast:L=$BASE+ws_hsplit_seed+trimul_t2fold+trimul_t1b8+trimul_t1b8_il16"
    run_one base2    "ws_base:fast:L=$BASE"
    ;;
  scrB)
    run_one base1    "ws_base:fast:L=$BASE"
    run_one pairln   "ws_pairln:fast:L=$BASE+pair_ln+pair_ln_hm"
    run_one apb      "ws_apb:fast:L=$BASE+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
    run_one allB     "ws_allB:fast:L=$BASE+pair_ln+pair_ln_hm+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
    run_one base2    "ws_base:fast:L=$BASE"
    ;;
  scrC)
    run_one base1    "ws_base:fast:L=$BASE"
    run_one ditcore  "ws_ditcore:fast:L=$BASE+dit_w8+dit_cond_l1_b1+dit_cond_hifi2+atom_adaln32"
    run_one ditall   "ws_ditall:fast:L=$BASE+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
    run_one base2    "ws_base:fast:L=$BASE"
    ;;
  scrD)
    run_one base1    "ws_base:fast:L=$BASE"
    run_one tlofi    "ws_tlofi:fast:L=$BASE+triatt_lofi"
    run_one tb8      "ws_tb8:fast:L=$BASE+triatt_bias_b8"
    run_one tprec    "ws_tprec:fast:L=$BASE+trimul_tail_hifi2+trimul_bres_b8+trimul_gin_b8+trimul_gin_w8+trimul_sig_lut2+ws_lut2"
    run_one allD     "ws_allD:fast:L=$BASE+triatt_lofi+triatt_bias_b8+trimul_tail_hifi2+trimul_bres_b8+trimul_gin_b8+trimul_gin_w8+trimul_sig_lut2+ws_lut2"
    run_one base2    "ws_base:fast:L=$BASE"
    ;;
  rate)
    run_rate() {
      local tag=$1 lv=$2 s=$3
      echo "=== START $(date -u +%FT%TZ) chip=$CHIP mode=rate tag=$tag samples=$s sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
      if [ -n "$lv" ]; then
        TT_BIO_LEVERS="$lv" timeout 2400 "$PY" perf/of3_4xpd/xmodel_ab.py --model opendde-v2 --tree "$WT"             --size 512 --target cdk2x2 --fast --repeat 3 --samples "$s" --max-parallel-samples "$s"             --label "$tag" --out "$OUT/rate_c${CHIP}_${tag}.json" >> "$LOG" 2>&1
      else
        env -u TT_BIO_LEVERS timeout 2400 "$PY" perf/of3_4xpd/xmodel_ab.py --model opendde-v2 --tree "$WT"             --size 512 --target cdk2x2 --fast --repeat 3 --samples "$s" --max-parallel-samples "$s"             --label "$tag" --out "$OUT/rate_c${CHIP}_${tag}.json" >> "$LOG" 2>&1
      fi
      rc=$?
      echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$tag ===" >> "$LOG"
    }
    run_rate base_s1  ""      1
    run_rate cand_s1  "$BASE" 1
    run_rate base_s5  ""      5
    run_rate cand_s5  "$BASE" 5
    run_rate cand_s8  "$BASE" 8
    run_rate base_s8  ""      8
    run_rate cand_s16 "$BASE" 16
    run_rate base_s16 ""      16
    ;;
  *) echo "bad mode: $MODE" >> "$LOG"; exit 2 ;;
esac
echo "=== DONE $(date -u +%FT%TZ) chip=$CHIP mode=$MODE ===" >> "$LOG"
