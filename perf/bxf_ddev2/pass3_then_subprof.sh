#!/usr/bin/env bash
# bxf-ddev2: when this chip's pass-3 legs end, re-size the three sub-ops the next fused kernel would target,
# ON TOP OF THE STACK (the 7.6 / 5.1 / 5.0 s figures were measured on an older arm). Keeps the chip loaded
# across the turn boundary instead of idling it between the screen and the kernel work.
# Usage: pass3_then_subprof.sh <chip> [families]
set -u
CHIP=$1
FAM=${2:-trunk,refiner,conf}
WT=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/subprof_stack
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$WT/.metal-cache-c$CHIP PYTHONPATH=$WT
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$WT" || exit 1

WS="-ws_chain-ws_ln+triatt_sdpa_tail+triatt_tail_wmc+triatt_tail_t_pipe+triatt_tail_pg+triatt_tail_zt+triatt_tail_free+triatt_head_groups+triatt_pack_grid+triatt_stream+ws_hsplit+ws_hsplit_mmred+ws_hsplit_wmc+ws_b8_plain+ws_l1acc+trimul_t1_big+trimul_t1_c256+trimul_t1_il4+trimul_t2_wmc+dit_adaln_m5+dit_mask_mcast+dit_hifi2+dit_kv_res+pz_rows_dev+small_mm+atom_frame+trimul_bres_hifi2+trimul_gin_hifi2+trimul_t1_wstream"
APB="+apb_qkvg+apb_qkvf_bf16+apb_cat+pwa_heads"
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
STACK="${WS}+triatt_lofi${APB}${DIT}"
LOG="$OUT/c${CHIP}.log"

# Wait for this chip's own pass-3 legs. Bounded: 50 min, then take the chip anyway rather than idle it.
for _ in $(seq 1 300); do
  pgrep -f "bench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done
echo "=== START $(date -u +%FT%TZ) chip=$CHIP families=$FAM sha=$(git rev-parse --short HEAD) ===" >> "$LOG"
timeout 3600 "$PY" perf/bxf_ddev2/subprof.py --out "$OUT/c${CHIP}" --size 512 \
    --fast --levers="$STACK" --families "$FAM" >> "$LOG" 2>&1
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) chip=$CHIP rc=$rc ===" >> "$LOG"
