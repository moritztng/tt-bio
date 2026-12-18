#!/usr/bin/env bash
# bxf-ddev2 pass 2 on BH Galaxy .33 (160 W): price the three extra levers that screened positive on top
# of fastnk_b8_ws (paired ABBA), take a second chip's reading of the s16 rate cell, and profile the host.
# Usage: fast_pass2_33.sh <chip> <xlevA|xlevB|xlevC|xlevD|rate16base|rate16cand|hostprof>
set -u
CHIP=$1 MODE=$2
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/pass2b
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
LOG="$OUT/${MODE}_c${CHIP}.log"

run_one() {
  local tag=$1 lv=$2
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP mode=$MODE tag=$tag sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  timeout 2400 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/${MODE}_c${CHIP}_${tag}" --chip "$CHIP" \
      --arm "${tag}:fast:L=${lv}" --inputs 9TH6_512 --seed 101 --warm 3 --samples 1 \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
  rc=$?
  echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$tag ===" >> "$LOG"
}
seq_run() { local i=0; for a in "$@"; do i=$((i+1)); case $a in
    base)   run_one "l${i}_base"   "$WS" ;;
    stack)  run_one "l${i}_stack"  "$STACK" ;;
    tlofi)  run_one "l${i}_tlofi"  "${WS}+triatt_lofi" ;;
    apb)    run_one "l${i}_apb"    "${WS}${APB}" ;;
    ditall) run_one "l${i}_ditall" "${WS}${DIT}" ;;
    *) echo "bad arm $a" >> "$LOG"; return 2 ;; esac; done; }

run_rate() {  # <tag> <levers-or-empty> <samples>
  local tag=$1 lv=$2 s=$3
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP mode=rate tag=$tag samples=$s sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  if [ -n "$lv" ]; then
    TT_BIO_LEVERS="$lv" timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model opendde-v2 --tree "$WT" \
        --size 512 --target cdk2x2 --fast --repeat 3 --samples "$s" --max-parallel-samples "$s" \
        --label "$tag" --out "$OUT/rate_c${CHIP}_${tag}.json" >> "$LOG" 2>&1
  else
    env -u TT_BIO_LEVERS timeout 3600 "$PY" perf/of3_4xpd/xmodel_ab.py --model opendde-v2 --tree "$WT" \
        --size 512 --target cdk2x2 --fast --repeat 3 --samples "$s" --max-parallel-samples "$s" \
        --label "$tag" --out "$OUT/rate_c${CHIP}_${tag}.json" >> "$LOG" 2>&1
  fi
  rc=$?
  echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP tag=$tag ===" >> "$LOG"
}

case "$MODE" in
  xlevA) seq_run base stack stack base tlofi base ;;
  xlevB) seq_run stack base base stack apb base ;;
  xlevC) seq_run base stack stack base ditall base ;;
  xlevD) seq_run stack base base stack stack base ;;
  rate16base) run_rate p2_base_s16 ""       16; run_rate p2_base_s12 ""       12 ;;
  rate16cand) run_rate p2_cand_s16 "$WS"    16; run_rate p2_cand_s12 "$WS"    12 ;;
  hostprof)
    for s in 1 8; do
      echo "=== START $(date -u +%FT%TZ) chip=$CHIP mode=hostprof samples=$s ===" >> "$LOG"
      timeout 3600 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/subprof_cand_s${s}_c${CHIP}.json" \
          --size 512 --target cdk2x2 --samples "$s" --fast --levers="$WS" >> "$LOG" 2>&1
      rc=$?
      echo "=== END $(date -u +%FT%TZ) rc=$rc samples=$s ===" >> "$LOG"
    done ;;
  *) echo "bad mode: $MODE" >> "$LOG"; exit 2 ;;
esac
echo "=== DONE $(date -u +%FT%TZ) chip=$CHIP mode=$MODE ===" >> "$LOG"
