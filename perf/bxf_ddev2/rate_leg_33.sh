#!/usr/bin/env bash
# bxf-ddev2: ONE rate-cell leg, for replacing an arm a lease collision cost. Separate file from
# rate_cell_33.sh on purpose: editing a script that running bash instances are still reading is its own
# class of bug, so repairs never touch the sweep's own file.
# Usage: rate_leg_33.sh <chip> <width> <mainfast|mainnormal|cand|stack> [tag-suffix]
set -u
CHIP=$1 W=$2 ARM=$3 SUF=${4:-r}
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

case "$ARM" in
  mainfast)   SPEC="mainfast:fast" ;;
  mainnormal) SPEC="mainnormal" ;;
  cand)       SPEC="fastnk_b8_ws:fast:L=${WS}" ;;
  stack)      SPEC="stack:fast:L=${STACK}" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

TAG="rep_${ARM}_${SUF}"
LOG="$OUT/repair_w${W}_c${CHIP}.log"
for _ in $(seq 1 360); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
echo "=== START $(date -u +%FT%TZ) chip=$CHIP w=$W arm=$ARM load=$(cut -d' ' -f1-3 /proc/loadavg) ===" >> "$LOG"
timeout 5400 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/repair_w${W}_c${CHIP}_${TAG}" \
    --chip "$CHIP" --arm "$SPEC" --inputs 9TH6_512 --seed 101 --warm 2 --samples "$W" \
    --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) chip=$CHIP w=$W arm=$ARM rc=$rc ===" >> "$LOG"
