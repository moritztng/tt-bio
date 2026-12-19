#!/usr/bin/env bash
# Mol-1 (bxf-mol1): isolate the two levers that rode inside the `safe` / `nolofi` / `CAND` arms.
#
# `abba_safe_c4` (lab sha 9a6b0827c) read 37.785 s/fold @ 1312 MHz and was recorded as
# "L3_CLEAN + trimul_t1_wstream + ws_bh_chunks". It was not: its lever string also turned
# `ws_hsplit` OFF and `trimul_t1b8_near` ON. The same recorded stack WITHOUT those two reads
# 40.263 s/fold @ 1312 MHz today (`wsi_b1`, same tree content, same harness, same fixture), so
# the pair is worth ~2.48 s/fold = 1.066x and has never been priced or graded on its own.
#
# Both levers are already on main (`tt_bio/tenstorrent.py`, `pair_swiglu_ws` kernel), so this is
# arming only: it can land from `wk/bxf-mol1` with no unmerged kernel.
#
#   pair: A/B/B/A, B = L3_CLEAN - ws_hsplit + trimul_t1b8_near   (the gate: a stack is approved as a stack)
#   attr: A/N/H/H/N/A, N = + trimul_t1b8_near, H = - ws_hsplit   (attribution only)
#
# Usage: nearhs_price.sh [chip] [pair|attr]
set -u
CHIP="${1:-16}"
MODE="${2:-pair}"
LAB=/home/ttuser/bxf/bxf-mol1-v3
OUT=$LAB/artifacts/bxf-mol1/nh_${MODE}_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"
NOHS="${L3_CLEAN/+ws_hsplit/-ws_hsplit}"
PAIR="$NOHS+trimul_t1b8_near"
NEAR="$L3_CLEAN+trimul_t1b8_near"

mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }

waited=0
while claimed; do
  [ "$waited" -ge 10800 ] && { echo "$(date -u +%FT%TZ) GIVING UP: chip $CHIP still claimed after 3 h" >> "$OUT/run.log"; exit 3; }
  sleep 120; waited=$((waited+120))
done
echo "$(date -u +%FT%TZ) chip $CHIP free after ${waited}s wait" >> "$OUT/run.log"

rate_leg() {  # <name> <levers>
  local name="$1" levers="$2"
  [ -s "$OUT/$name/res.json" ] && return 0
  if claimed; then echo "$(date -u +%FT%TZ) REFUSED $name: chip $CHIP claimed" >> "$OUT/run.log"; return 1; fi
  export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
  mkdir -p "$TT_METAL_CACHE" "$OUT/$name"; cd "$LAB" || return 2
  echo "$(date -u +%FT%TZ) START $name (rate B=4)" >> "$OUT/run.log"
  timeout 3600 "$PY" perf/bxf_mol1/rate.py --width 4 --no-overlap --warmup 1 --duration-s 1 \
    --min-folds 4 --max-folds 4 --label "$name" --levers="$levers" \
    --out "$OUT/$name/res.json" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> "$OUT/run.log"
}

case "$MODE" in
  pair)
    rate_leg nh_a1 "$L3_CLEAN"
    rate_leg nh_b1 "$PAIR"
    rate_leg nh_b2 "$PAIR"
    rate_leg nh_a2 "$L3_CLEAN"
    ;;
  attr)
    rate_leg nh_a1 "$L3_CLEAN"
    rate_leg nh_n1 "$NEAR"
    rate_leg nh_h1 "$NOHS"
    rate_leg nh_h2 "$NOHS"
    rate_leg nh_n2 "$NEAR"
    rate_leg nh_a2 "$L3_CLEAN"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2;;
esac
echo "=== nh $MODE done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
