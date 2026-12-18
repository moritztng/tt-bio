#!/bin/bash
# bxf-esmf s2: full 4-cell coarse+subkernel census + BH lever A/B screen on qb2 chip 1.
set -u
WT=/home/ttuser/.coworker/wt/bxf-esmf
PY=/home/ttuser/tt-bio-dev/env/bin/python3
OUT=$WT/artifacts/bxf-esmf/s2
CEN=$WT/artifacts/bxf-esmf/census2
LOG=$OUT/run.log
mkdir -p "$OUT" "$CEN"
cd "$WT" || exit 1

export TT_VISIBLE_DEVICES=1
export TT_BIO_LEASE_CARDS=1
export TT_BIO_LEASE_HOLDER=worker:bxf-esmf

echo "=== s2 START $(date -u +%FT%TZ) pid=$$ ===" >> "$LOG"

# Part A: Coarse traced census + trimul/swiglu sub-kernel split for all 4 cells
for spec in "esmfold2-fast:normal" "esmfold2-fast:fast" "esmfold2:normal" "esmfold2:fast"; do
  model=${spec%:*}; mode=${spec##*:}
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  outf="$CEN/${model}-${mode}.json"
  echo "=== CENSUS $(date -u +%FT%TZ) ${model}-${mode} ===" >> "$LOG"
  flock /home/ttuser/spd_qb2_chip1.lock timeout 360 "$PY" perf/bxf_esmf/census_coarse.py \
    --model "$model" --warm 3 $fastflag --out "$outf" >> "$LOG" 2>&1
  echo "=== CENSUS rc=$? $(date -u +%FT%TZ) ${model}-${mode} ===" >> "$LOG"
done

# Part B: BH already-implemented lever screen on esmfold2-fast (ABBA repeat=4, AICLK sampled)
# Order: highest-impact trunk levers first (trimul + SwiGLU), then diffusion, then ESMC LM.
ARMS=(
  "trimul_t1b8:normal"
  "trimul_t1b8_near:normal"
  "trimul_t1g8:normal"
  "trimul_bres_hifi2:normal"
  "trimul_tail_hifi2:normal"
  "trimul_t1_fgate:normal"
  "trimul_t1_fgate,trimul_t1_fgmask:normal"
  "trimul_t1split:normal"
  "trimul_t1_lut2z:normal"
  "trimul_sig_lut2:normal"
  "trimul_t2_psig:normal"
  "trimul_t2_wmc:normal"
  "trimul_t1_il4,trimul_t1_il4g:normal"
  "trimul_t1_lnpass:normal"
  "trimul_t1_hrr:normal"
  "ws_lofi:normal"
  "trunk_hifi2:normal"
  "ws_lut2:normal"
  "ws_l1acc:normal"
  "ws_hsplit:normal"
  "ws_hsplit,ws_hsplit_wmc,ws_hsplit_seed,ws_hsplit_mmred:normal"
  "dit_shoist:normal"
  "atom_l1:normal"
  "ef2_atom_rope:normal"
  "ef2_lm_combine:normal"
  "lm_sdpa_stock,lm_ln_stock:normal"
  "lm_qk_chain,lm_gate_ng,lm_k64,lm_linear:normal"
  "trimul_t1b8:fast"
  "trimul_bres_hifi2:fast"
  "trimul_tail_hifi2:fast"
  "trimul_t1_fgate:fast"
  "trimul_t1_lnpass:fast"
  "trimul_t2_psig:fast"
  "ws_hsplit,ws_hsplit_wmc,ws_hsplit_seed,ws_hsplit_mmred:fast"
  "dit_shoist:fast"
  "atom_l1:fast"
  "ef2_atom_rope:fast"
)

for spec in "${ARMS[@]}"; do
  levers=${spec%:*}; mode=${spec##*:}
  tag=$(echo "$levers" | tr , +)-$mode
  fastflag=""; [ "$mode" = fast ] && fastflag="--fast"
  mkdir -p "$OUT/$tag"
  if [ -f "$OUT/$tag/result.json" ]; then
    echo "=== SKIP existing $tag ===" >> "$LOG"
    continue
  fi
  echo "=== ARM $(date -u +%FT%TZ) $tag ===" >> "$LOG"
  flock /home/ttuser/spd_qb2_chip1.lock timeout 360 "$PY" perf/of3_4xpd/xmodel_ab.py \
    --model esmfold2-fast --tree "$WT" --size 512 --repeat 4 \
    --label "$tag" $fastflag --ab-lever "$levers" \
    --out "$OUT/$tag/result.json" >> "$LOG" 2>&1
  echo "=== ARM rc=$? $(date -u +%FT%TZ) $tag ===" >> "$LOG"
done

echo "=== s2 ALL DONE $(date -u +%FT%TZ) ===" >> "$LOG"
