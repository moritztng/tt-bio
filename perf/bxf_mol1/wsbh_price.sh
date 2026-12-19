#!/usr/bin/env bash
# Mol-1 (bxf-mol1): is the lab tree inert when unarmed, and what is `ws_bh_chunks` worth on its own?
#
# `ws_bh_chunks` lives in `tt_bio/pair_swiglu_ws.py`, which IS on main: it widens the pair-SwiGLU
# weight-streaming chunk budget to 0.85 of a Blackhole L1 bank. It is this row's own lever, independent
# of `bxf-trimul`'s unmerged T1 `trimul_t1_wstream`, so it can land from `wk/bxf-mol1` once it is priced
# and graded. The digest ladder (digladder_c16) showed it moves the output, so a two-set grade is owed.
#
# Leg 1 (tree equivalence, law 1219b): `L3_CLEAN` on the LANDING tree, same input/seed/chip as the
# ladder's `dl3` on the lab tree. Equal digests mean the lab tree's unarmed extra code is inert and the
# lab-tree grade pairs transfer to what lands. Different digests mean they do not, and the grades move.
# Legs 2-5 (price): within-chip A/B/B/A at the shipped B=4 width on the lab tree, AICLK sampled in fold.
set -u
CHIP="${1:-16}"
INPUT="${2:-9TH6_512}"
LAND=/home/ttuser/bxf/bxf-mol1-l3land
LAB=/home/ttuser/bxf/bxf-mol1-v3
OUT=$LAB/artifacts/bxf-mol1/wsbh_c$CHIP
PY=/home/ttuser/bzg/env/bin/python3
CHIPOWN=/home/ttuser/bxf/galaxy-fill/chipown.py
L3_CLEAN="+triatt_ln+triatt_sdpa_tail+triatt_tail_zt+triatt_pack_grid+triatt_tail_t_pipe-trimul_t2cm+pair_x8t+ws_psilu+ws_lut2+ws_hsplit+ws_ln+ws_ln_resid+pair_ln+pair_ln_hm+apb_ln+apb_qkvg+apb_sdpa+apb_qkvf+apb_cat+pwa_heads+trimul_t1_lnpass+trimul_t1_hrr+trimul_t1_il4+trimul_t1_il4g+trimul_t1_fgate+trimul_t1b8+trimul_t2_psig+trimul_bres_bh+dit_mask_mcast+dit_kv_res+dit_q128+dit_rec_k+dit_step_mm+dit_gres+dit_mmgate+dit_lean+dit_hifi2+dit_adaln_m5+dit_mask_bf16+adaln32+atom_frame+atom_adaln32+atom_ws+atom_kvcat+atom_gres+small_mm+pz_rows_dev+dit_shoist_mm+dit_ew_f32"

mkdir -p "$OUT"
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export HUGGINGFACE_HUB_CACHE=/home/ttuser/bzg/cache/hf
export TT_BIO_OPENDDE_V2=/home/ttuser/bxf/drop/opendde_v2_rc_bf16.pt
export TT_VISIBLE_DEVICES=$CHIP TT_BIO_LEASE_CARDS=$CHIP TT_BIO_LEASE_HOLDER=worker:bxf-mol1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PGID=$(ps -o pgid= -p $$ | tr -d " ")
claimed() { case " $($PY "$CHIPOWN" claimed --exclude-pgid "$PGID" 2>/dev/null) " in *" $CHIP "*) return 0;; *) return 1;; esac; }
gate() { if claimed; then echo "$(date -u +%FT%TZ) REFUSED $1: chip $CHIP is claimed" >> "$OUT/run.log"; return 1; fi; }

bench_leg() {  # <name> <tree> <levers>
  local name="$1" tree="$2" levers="$3"
  [ -s "$OUT/$name/bench.jsonl" ] && return 0
  gate "$name" || return 1
  export PYTHONPATH="$tree" TT_METAL_CACHE="$tree/.metal-cache-c$CHIP"
  mkdir -p "$TT_METAL_CACHE"; cd "$tree" || return 2
  echo "$(date -u +%FT%TZ) START $name (bench, $tree)" >> "$OUT/run.log"
  timeout 7200 "$PY" perf/spd/bench.py --model mol1 --out "$OUT/$name" --chip "$CHIP" \
    --arm "$name:L=$levers" --inputs "$INPUT" --seed 101 --warm 1 \
    --data /home/ttuser/bxf/spd-data > "$OUT/$name.log" 2>&1
  local rc=$?   # taken on the line after the job, never inside an echo that also runs a command
  echo "$(date -u +%FT%TZ) END $name rc=$rc lines=$(wc -l < "$OUT/$name/bench.jsonl" 2>/dev/null || echo 0)" >> "$OUT/run.log"
}

rate_leg() {  # <name> <levers>
  local name="$1" levers="$2"
  [ -s "$OUT/$name/res.json" ] && return 0
  gate "$name" || return 1
  export PYTHONPATH="$LAB" TT_METAL_CACHE="$LAB/.metal-cache-c$CHIP"
  mkdir -p "$TT_METAL_CACHE" "$OUT/$name"; cd "$LAB" || return 2
  echo "$(date -u +%FT%TZ) START $name (rate B=4)" >> "$OUT/run.log"
  timeout 3600 "$PY" perf/bxf_mol1/rate.py --width 4 --no-overlap --warmup 1 --duration-s 1 \
    --min-folds 4 --max-folds 4 --label "$name" --levers="$levers" \
    --out "$OUT/$name/res.json" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name rc=$rc" >> "$OUT/run.log"
}

bench_leg landdl3 "$LAND" "$L3_CLEAN"
rate_leg  wsbh_a1 "$L3_CLEAN"
rate_leg  wsbh_b1 "$L3_CLEAN+ws_bh_chunks"
rate_leg  wsbh_b2 "$L3_CLEAN+ws_bh_chunks"
rate_leg  wsbh_a2 "$L3_CLEAN"
echo "=== wsbh done $(date -u +%FT%TZ) ===" >> "$OUT/run.log"
