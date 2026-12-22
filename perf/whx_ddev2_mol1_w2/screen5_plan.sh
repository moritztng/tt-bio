#!/usr/bin/env bash
# Ready-to-fire Screen 5/6 sweep for OpenDDE v2 & Mol-1 on a lent WH Galaxy.
# Usage:
#   CHIPS="12 13 14 15 16 17 18 19 20 21" OUT=/tmp/whx_s5 ./perf/whx_ddev2_mol1_w2/screen5_plan.sh
# Optional:
#   DRY=1 to print commands without running.
#   MODEL=opendde-v2 or MODEL=mol1 or MODEL=both (default: both).
#   PY=python3 (override with venv python on Galaxy host).
# Safety: never run on a Galaxy unless glx_elastic.py status shows owner=whx.
set -euo pipefail

CHIPS_STR="${CHIPS:-12 13 14 15 16 17 18 19 20 21}"
read -r -a CHIP_ARR <<< "$CHIPS_STR"
OUT="${OUT:-/tmp/whx_s5}"
MODEL="${MODEL:-both}"
PY="${PY:-python3}"
DRY="${DRY:-0}"
INPUTS="${INPUTS:-9TH6_512}"
SAMPLES="${SAMPLES:-5}"
WARM="${WARM:-2}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUNNER="$REPO_ROOT/perf/whx_ddev2_mol1_w2/run_knob.py"

DD_W3="+trimul_t1_wstream+ws_lut2+triatt_tail_pg+triatt_tail_zt+trimul_t1_gwrp4+trimul_t1_fgate+trimul_t1_wpair"
M1_W3="+triatt_tail_zt+triatt_head_groups+triatt_tail_free+triatt_pack_grid+triatt_tail_t_pipe+triatt_ln_b8+triatt_ln_b8g"

mkdir -p "$OUT"

run_arm() {
  local chip="$1" model="$2" name="$3" levers="$4" extra_env="$5"
  local arm_dir="$OUT/$name"
  local cmd=(env)
  if [[ -n "$extra_env" ]]; then
    # extra_env is space-separated KEY=VAL pairs (no spaces inside values)
    read -r -a env_arr <<< "$extra_env"
    cmd+=("${env_arr[@]}")
  fi
  cmd+=("$PY" "$RUNNER" --out "$arm_dir" --chip "$chip" --model "$model"
        --arm "${name}:fast:trace:L=${levers}" --inputs "$INPUTS"
        --samples "$SAMPLES" --warm "$WARM")
  if [[ "$DRY" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi
  mkdir -p "$arm_dir"
  "${cmd[@]}" > "$arm_dir/stdout.log" 2>&1 &
  echo "[launch] chip=$chip model=$model arm=$name pid=$! log=$arm_dir/stdout.log"
}

wait_batch() {
  if [[ "$DRY" == "1" ]]; then return 0; fi
  local rc=0
  for pid in $(jobs -p); do
    if ! wait "$pid"; then
      echo "[warn] pid=$pid exited non-zero"
      rc=1
    fi
  done
  return "$rc"
}

idx=0
next_chip() {
  NEXT_CHIP="${CHIP_ARR[$((idx % ${#CHIP_ARR[@]}))]}"
  idx=$((idx + 1))
}

if [[ "$MODEL" == "both" || "$MODEL" == "opendde-v2" ]]; then
  echo "=== OpenDDE v2 Screen 5 ==="
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_base "$DD_W3" ""
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_bres_ext "$DD_W3" "TT_BIO_BRES_WH_EXT=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_t2_pace "$DD_W3" "TT_BIO_BRES_WH_EXT=1 TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T2_XPACE=2,T2_GPACE=2,T2_WPACE=2,T2_LN_BLK=4"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_t2_fused "${DD_W3}+trimul_ln_fused" "TT_BIO_BRES_WH_EXT=1 TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T2_LN_BATCH=True,T2_LN_FUSED=3,T2_LN_BLK=4"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_hs_c5 "${DD_W3}+ws_hsplit+ws_hsplit_mmred" "TT_BIO_MOD_ATTRS=tt_bio.pair_swiglu_ws:WS_LN_BLK=4,WS_LN_FAST=True,HS_LN_FAST=True,HS_PIPE=1,HS_WBLK=4,HS_TAIL_WMC=True,HS_LUT2=True"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_pf_trace "$DD_W3" "TT_BIO_PTX_PF_TRACE=1 TT_BIO_PTX_PF_TRACE_WH=1 TT_BIO_PTX_CYCLE0_ZERO=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_wstream "${DD_W3}+triatt_ln_b8+triatt_ln_b8g" "TT_BIO_MOD_ATTRS=tt_bio.triatt_ln:W_STREAM=True,WS_BUFS=2,BBLK=4,MV_CACHE=True"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_ta_c5 "$DD_W3" "TT_BIO_MOD_ATTRS=tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_ta_wh "${DD_W3}+triatt_tail_wh_noc+triatt_tail_wh_seed+triatt_tail_wh_gpt" "TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_st8 "$DD_W3" "TT_BIO_TRIATT_STREAMING=8 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_kv_chain "$DD_W3" "TT_BIO_MOD_ATTRS=tt_bio.triatt_sdpa:KV_CHAIN[wormhole]=True"
  # pair_bfp8z intentionally excluded (dropped from BH_FAST_BXF3X in 36c96b9605 after S11 9W3L regression).
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s5_dd_t12_c5 "${DD_W3}+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb" "TT_BIO_BRES_WH_EXT=1 TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T1_WS_QC=4,T1_WS_IL=16,T1_WFL=1,T1_PSIG_NOSTALL=True,T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"
  wait_batch || true
fi

if [[ "$MODEL" == "both" || "$MODEL" == "mol1" ]]; then
  echo "=== Mol-1 Screen 5 ==="
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_base "$M1_W3" ""
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_b8_drop24 "$M1_W3" "TT_BIO_MOL1_WH_TAIL_DROP_START=24"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_b8_drop28 "$M1_W3" "TT_BIO_MOL1_WH_TAIL_DROP_START=28"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_t2_fused "${M1_W3}+trimul_ln_fused" "TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T2_LN_BATCH=True,T2_LN_FUSED=3,T2_LN_BLK=4"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_hs_c5 "${M1_W3}+ws_hsplit+ws_hsplit_mmred" "TT_BIO_MOD_ATTRS=tt_bio.pair_swiglu_ws:HSPLIT_EQUAL_H=20,WS_LN_BLK=4,WS_LN_FAST=True,HS_LN_FAST=True,HS_PIPE=1,HS_WBLK=4,HS_TAIL_WMC=True,HS_LUT2=True"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_pf_trace "$M1_W3" "TT_BIO_PTX_PF_TRACE=1 TT_BIO_PTX_PF_TRACE_WH=1 TT_BIO_PTX_CYCLE0_ZERO=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_wstream "$M1_W3" "TT_BIO_MOD_ATTRS=tt_bio.triatt_ln:W_STREAM=True,WS_BUFS=2,BBLK=4,MV_CACHE=True"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_ta_c5 "$M1_W3" "TT_BIO_MOD_ATTRS=tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_ta_wh "${M1_W3}+triatt_tail_wh_noc+triatt_tail_wh_seed+triatt_tail_wh_gpt" "TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_st8 "$M1_W3" "TT_BIO_TRIATT_STREAMING=8 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_t1_push "${M1_W3}+trimul_t1_gwrp4+trimul_t1_wpair+trimul_t1_xn8+trimul_sig_lut2+trimul_skip_ones_mask+t1_lut2z_ns" ""
  # pair_bfp8z intentionally excluded (dropped from BH_FAST_BXF3X in 36c96b9605 after S11 9W3L regression).
  next_chip; run_arm "$NEXT_CHIP" mol1 s5_m1_t12_c5 "${M1_W3}+trimul_t1_wstream+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb" "TT_BIO_BRES_WH_EXT=1 TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T1_WS_QC=4,T1_WS_IL=16,T1_WFL=1,T1_PSIG_NOSTALL=True,T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"
  wait_batch || true
fi

echo "=== Screen 5 complete: $OUT ==="
