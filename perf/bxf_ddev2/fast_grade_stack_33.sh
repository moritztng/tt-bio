#!/usr/bin/env bash
# bxf-ddev2 on BH Galaxy .33: two-set --samples 5 grade of the pass-2 STACK arm
# (fastnk_b8_ws + triatt_lofi + the apb set + the 17-lever DiT set). Graded as a stack, never by summing the
# singles. Scores against the fastbase arms fast_grade_33.sh already produced, so only 2 chips are needed.
# Usage: fast_grade_stack_33.sh <chip> <s11-stack|s512-stack>
set -u
CHIP=$1 ARM=$2
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
G=$WT/artifacts/bxf-ddev2/fast_grade
mkdir -p "$G"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$TT_METAL_CACHE"
WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
APB="+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
STACK="${WS}+triatt_lofi${APB}${DIT}"
S11=9TH6,9W89,9W8A,9TY2,9W3L,9LV4,9LLG,28VJ,9HL2,9DBP,9PCQ
S512=$(echo "$S11" | sed "s/,/_512,/g; s/$/_512/")
case "$ARM" in
  s11-stack)  IN=$S11 ;;
  s512-stack) IN=$S512 ;;
  *) echo "bad arm: $ARM"; exit 2 ;;
esac
cd "$WT" || exit 1
L="$G/$ARM.log"
echo "=== START $(date -u +%FT%TZ) chip=$CHIP arm=$ARM sha=$(git rev-parse --short HEAD) ===" >> "$L"
timeout 28800 "$PY" perf/spd/bench.py --model opendde-v2 --out "$G/$ARM/c$CHIP" --chip "$CHIP" \
    --arm "stack:fast:L=$STACK" --inputs "$IN" --seed 101 --warm 3 --samples 5 \
    --data /home/ttuser/bxf/spd-data >> "$L" 2>&1
rc=$?
echo "=== END $(date -u +%FT%TZ) rc=$rc chip=$CHIP arm=$ARM ===" >> "$L"
