#!/usr/bin/env bash
# Screen 7: Stack verified Screen 5/6 winners WITHOUT killing trimul_t1_wstream (drop T1_WS_QC=4 / T1_WS_IL=16),
# test isolated t2pk stack on both OpenDDE v2 and Mol-1, isolate wh_gpt on Mol-1, and probe Mol-1 T1_WSTREAM=2.
set -euo pipefail

CHIPS_STR="${CHIPS:-12 13 14 15 16 17 18 19 20 21}"
read -r -a CHIP_ARR <<< "$CHIPS_STR"
OUT="${OUT:-/tmp/whx_s7}"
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

TA_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
TA_WS_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
# T2PK attrs ONLY (do NOT override T1_WS_QC / T1_WS_IL so OpenDDE v2 keeps trimul_t1_ws=2176!)
T2_C5="tt_bio.trimul_tail:T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"
T2_LEVERS="+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb"

mkdir -p "$OUT"

run_arm() {
  local chip="$1" model="$2" name="$3" levers="$4" extra_env="$5"
  local arm_dir="$OUT/$name"
  local cmd=(env)
  if [[ -n "$extra_env" ]]; then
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
  echo "=== OpenDDE v2 Screen 7 ==="
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_base "$DD_W3" ""
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_t2_keepws "${DD_W3}${T2_LEVERS}" "TT_BIO_MOD_ATTRS=$T2_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_st1_gpt "${DD_W3}+triatt_tail_wh_gpt" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_stack "${DD_W3}+triatt_tail_wh_gpt+triatt_ln_b8+triatt_ln_b8g" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$TA_WS_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_stack_t2 "${DD_W3}+triatt_tail_wh_gpt+triatt_ln_b8+triatt_ln_b8g${T2_LEVERS}" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=${TA_WS_C5};${T2_C5}"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s7_dd_stack_no_ws "${DD_W3}+triatt_tail_wh_gpt+triatt_ln_b8+triatt_ln_b8g${T2_LEVERS}" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=${TA_C5};${T2_C5}"
  wait_batch || true
fi

if [[ "$MODEL" == "both" || "$MODEL" == "mol1" ]]; then
  echo "=== Mol-1 Screen 7 ==="
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_base "$M1_W3" ""
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_t2_only "${M1_W3}${T2_LEVERS}" "TT_BIO_MOD_ATTRS=$T2_C5"
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_t1ws_only "${M1_W3}+trimul_t1_wstream" ""
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_wh_gpt "${M1_W3}+triatt_tail_wh_gpt" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_stack_t2 "${M1_W3}+triatt_tail_wh_gpt${T2_LEVERS}" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=${TA_C5};${T2_C5}"
  next_chip; run_arm "$NEXT_CHIP" mol1 s7_m1_stack_all "${M1_W3}+triatt_tail_wh_gpt+trimul_t1_wstream${T2_LEVERS}" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=${TA_WS_C5};${T2_C5}"
  wait_batch || true
fi

echo "=== Screen 7 complete: $OUT ==="
