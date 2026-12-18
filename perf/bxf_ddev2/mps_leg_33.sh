#!/usr/bin/env bash
# bxf-ddev2: ONE sample-axis leg at a chosen max_parallel_samples, for the edm_sample census.
#
# Why this exists: protenix.DEFAULT_MAX_PARALLEL_SAMPLES is 5, so a 16-sample fold is denoised
# as four chunks of four, and the device-resident EDM rollout (lever edm_device, in
# DiffusionModule.rollout_device) is gated on `width >= M`, i.e. the whole multiplicity in ONE
# chunk. Above five samples it therefore never fires: every step pays a host round trip and the
# step count multiplies by the chunk count. The rate cell read 3.238 s/sample for main normal and
# 2.725 s/sample for the stack with that cap in force on both arms.
#
# Usage: mps_leg_33.sh <chip> <mps|def> <mainfast|mainnormal|cand|stack> <width> [tag-suffix]
set -u
CHIP=$1 MPS=$2 ARM=$3 W=$4 SUF=${5:-a}
WT=/home/ttuser/bxf/ddev2-mps
CACHE_TREE=/home/ttuser/bxf/bxf-ddev2-xn8
PY=/home/ttuser/bzg/env/bin/python3
OUT=$WT/artifacts/bxf-ddev2/mps33
mkdir -p "$OUT"
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-ddev2
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export TT_METAL_CACHE=$CACHE_TREE/.metal-cache-c$CHIP PYTHONPATH=$WT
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

if [ "$MPS" = "def" ]; then
  MPSARG=""
else
  MPSARG="$MPS"
fi

TAG="w${W}_mps${MPS}_${ARM}_c${CHIP}_${SUF}"
LOG="$OUT/${TAG}.log"

# A leg never starts onto a chip another bench already holds: the lease error is a real
# co-tenant, not a stale lease, and it costs the whole leg.
for _ in $(seq 1 540); do
  pgrep -f "[b]ench.py .*--chip $CHIP " > /dev/null || break
  sleep 10
done

echo "=== START $(date -u +%FT%TZ) chip=$CHIP w=$W mps=$MPS arm=$ARM load=$(cut -d' ' -f1-3 /proc/loadavg) ===" >> "$LOG"
if [ -z "$MPSARG" ]; then
  timeout 7200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$TAG" \
      --chip "$CHIP" --arm "$SPEC" --inputs 9TH6_512 --seed 101 --warm 2 --samples "$W" \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
else
  timeout 7200 "$PY" perf/spd/bench.py --model opendde-v2 --out "$OUT/$TAG" \
      --chip "$CHIP" --arm "$SPEC" --inputs 9TH6_512 --seed 101 --warm 2 --samples "$W" \
      --max-parallel-samples "$MPSARG" \
      --data /home/ttuser/bxf/spd-data >> "$LOG" 2>&1
fi
rc=$?   # before any command substitution
echo "=== END $(date -u +%FT%TZ) chip=$CHIP w=$W mps=$MPS arm=$ARM rc=$rc ===" >> "$LOG"
