#!/usr/bin/env bash
# bxf-ddev2: the RATE cell the BXF charter reads the >= 1.5x bar on (s/fold at the best sample width),
# for OpenDDE v2 on BH Galaxy .33. Every arm of a width runs in ONE session on ONE chip, base bracketed on
# both ends, so a width is priced in its own load environment.
#   fastsweep <chip> <width>  main --fast | fastnk_b8_ws | pass-2 stack | main --fast
#   normcmp   <chip> <width>  main normal | pass-2 stack --fast | main normal   (main at its BEST mode)
# Usage: rate_cell_33.sh <mode> <chip> <width>
set -u
MODE=$1 CHIP=$2 W=$3
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/rate33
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
LOG="$OUT/${MODE}_w${W}_c${CHIP}.log"

# A leg: arm spec is built here so "fast" and "normal" differ only in the mode token.
# Wait until no other process holds this chip. The first launch of this cell collided with the tail of the
# pass-3 legs and lost three first legs to DeviceInUseError, which costs the ABBA its bracket.
wait_free() {
  local i
  for i in $(seq 1 360); do
    pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || return 0
    sleep 10
  done
  echo "=== WAIT-TIMEOUT $(date -u +%FT%TZ) chip=$CHIP still held after 3600s ===" >> "$LOG"
  return 1
}

run_one() {
  local tag=$1 spec=$2
  wait_free
  echo "=== START $(date -u +%FT%TZ) chip=$CHIP w=$W tag=$tag load=$(cut -d' ' -f1-3 /proc/loadavg) sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
  timeout 5400 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/${MODE}_w${W}_c${CHIP}_${tag}" \
      --chip "$CHIP" --arm "$spec" --inputs 9TH6_512 --seed 101 --warm 2 --samples "$W" \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
  local rc=$?   # before any command substitution
  echo "=== END $(date -u +%FT%TZ) chip=$CHIP w=$W tag=$tag rc=$rc ===" >> "$LOG"
}

case "$MODE" in
  fastsweep)
    run_one l1_base  "mainfast:fast"
    run_one l2_cand  "fastnk_b8_ws:fast:L=${WS}"
    run_one l3_stack "stack:fast:L=${STACK}"
    run_one l4_base  "mainfast:fast"
    ;;
  normcmp)
    run_one l1_norm  "mainnormal"
    run_one l2_stack "stack:fast:L=${STACK}"
    run_one l3_norm  "mainnormal"
    ;;
  base1)   run_one r_base "mainfast:fast" ;;
  norm1)   run_one r_norm "mainnormal" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
