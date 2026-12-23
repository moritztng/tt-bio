#!/usr/bin/env bash
# Screen 6: WH streaming mode sweep (st1/st2/st5), fixed ta_c5 (SIG_PACK_STALL), fixed hs_c5 (WS_HS_WBLK),
# stacked winners, and isolated triatt_tail_wh_* flags.
set -euo pipefail

CHIPS_STR="${CHIPS:-12 13 14 15 16 17 18 19 20 21}"
read -r -a CHIP_ARR <<< "$CHIPS_STR"
OUT="${OUT:-/tmp/whx_s6}"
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

TA_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
WS_C5="tt_bio.triatt_ln:W_STREAM=True,WS_BUFS=2,BBLK=4,MV_CACHE=True"
TA_WS_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
HS_DD="tt_bio.pair_swiglu_ws:WS_LN_BLK=4,WS_LN_FAST=True,HS_LN_FAST=True,HS_PIPE=1,HS_WBLK=4,HS_TAIL_WMC=True,HS_LUT2=True"
HS_M1="tt_bio.pair_swiglu_ws:HSPLIT_EQUAL_H=20,WS_LN_BLK=4,WS_LN_FAST=True,HS_LN_FAST=True,HS_PIPE=1,HS_WBLK=4,HS_TAIL_WMC=True,HS_LUT2=True"

if [[ "$MODEL" == "both" || "$MODEL" == "opendde-v2" ]]; then
  echo "=== OpenDDE v2 Screen 6 ==="
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_base "$DD_W3" ""
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_ta_c5 "$DD_W3" "TT_BIO_MOD_ATTRS=$TA_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st1_ta "$DD_W3" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$TA_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st1_ws "${DD_W3}+triatt_ln_b8+triatt_ln_b8g" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$WS_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_combo "${DD_W3}+triatt_ln_b8+triatt_ln_b8g" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$TA_WS_C5"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st2 "$DD_W3" "TT_BIO_TRIATT_STREAMING=2 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st5 "$DD_W3" "TT_BIO_TRIATT_STREAMING=5 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st1_b8 "${DD_W3}+triatt_ln_b8+triatt_ln_b8g" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_wh_noc "${DD_W3}+triatt_tail_wh_noc" "TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_wh_seed "${DD_W3}+triatt_tail_wh_seed" "TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_wh_gpt "${DD_W3}+triatt_tail_wh_gpt" "TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" opendde-v2 s6_dd_st1_t2 "${DD_W3}+trimul_ln_fused" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=tt_bio.trimul_tail:T2_LN_BATCH=True,T2_LN_FUSED=3,T2_LN_BLK=4"
  wait_batch || true
fi

if [[ "$MODEL" == "both" || "$MODEL" == "mol1" ]]; then
  echo "=== Mol-1 Screen 6 ==="
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_base "$M1_W3" ""
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_ta_c5 "$M1_W3" "TT_BIO_MOD_ATTRS=$TA_C5"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_hs_c5 "${M1_W3}+ws_hsplit+ws_hsplit_mmred" "TT_BIO_MOD_ATTRS=$HS_M1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_st1 "$M1_W3" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_st1_ta "$M1_W3" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$TA_C5"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_st2 "$M1_W3" "TT_BIO_TRIATT_STREAMING=2 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_st5 "$M1_W3" "TT_BIO_TRIATT_STREAMING=5 TT_BIO_TRIATT_FAST_READ=1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_combo "${M1_W3}+ws_hsplit+ws_hsplit_mmred" "TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=$TA_WS_C5;$HS_M1"
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_t2_lut2 "${M1_W3}+t2_sig_lut2+t2_ln_fold_gb" ""
  next_chip; run_arm "$NEXT_CHIP" mol1 s6_m1_wh_noc "${M1_W3}+triatt_tail_wh_noc" "TT_BIO_TRIATT_FAST_READ=1"
  wait_batch || true
fi

echo "=== Screen 6 complete: $OUT ==="
