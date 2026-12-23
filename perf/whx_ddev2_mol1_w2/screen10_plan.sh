#!/usr/bin/env bash
# Screen 10: High-impact untouched WH levers & knobs for OpenDDE v2 and Mol-1.
# - w8: triatt_ln_w8 + trimul_t2_w8 (bfp8 weights in triatt_ln & trimul T2)
# - qkvg_sig: dit_qkvg_sig (fused sigmoid gate in qkvg_8x8, now unblocked on WH)
# - t1_fast: T1_ZPRE=4, T1_FGD=4, T1_GOUT_FL=3 (safe with T1OR), T1_PSIG_NOSTALL, T1_WFL=1, T1_LN_FUSED=3, T1_LN_BLK=4, T1_NB=8
#   (plus gwrp4/fgate/wpair on Mol-1, which only OpenDDE v2 had)
# - t2_fast: T2_LN_BLK=4, T2_LN_FAST, T2_LN_BATCH, T2_LN_FUSED=3, T2_SBW=4, T2_DROP_VAR=1, T2_RETILE_BATCH=1, T2_RT_ALIAS=1, T2PK_ROT
# - ta_opt: triatt_ln LN_BLK=4, R_PACE=4, L1_OUTS='b', MIN_FREE_L1=400000 (+head_groups/tail_free/t_pipe on DD)
# - stack10: all 5 combined
# Emits pool scripts compatible with .111 ~/spd/pool/queue + run_cell.sh.
set -euo pipefail

SHA="${SHA:-head}"
OUT_BASE="${OUT_BASE:-$HOME/whx/whx-ddev2-mol1-w2/out/s10_${SHA}}"
TREE_DIR="${TREE_DIR:-$HOME/whx/whx-ddev2-mol1-w2/trees/t${SHA}}"
POOL_DIR="${POOL_DIR:-$HOME/spd/pool/queue}"
RUN_CELL="${RUN_CELL:-/home/ubuntu/spd/spd-orchestrator/run_cell.sh}"
PY="${PY:-/home/ubuntu/japanfold/venv/bin/python3}"
PRIO="${PRIO:-2}"
DRY="${DRY:-0}"
INPUTS="${INPUTS:-9TH6_512}"
SAMPLES="${SAMPLES:-5}"
WARM="${WARM:-2}"

DD_BASE_L="+trimul_t1_wstream+ws_lut2+triatt_tail_pg+triatt_tail_zt+trimul_t1_gwrp4+trimul_t1_fgate+trimul_t1_wpair+triatt_tail_wh_gpt+triatt_ln_b8+triatt_ln_b8g+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb"
M1_BASE_L="+triatt_tail_zt+triatt_head_groups+triatt_tail_free+triatt_pack_grid+triatt_tail_t_pipe+triatt_ln_b8+triatt_ln_b8g+triatt_tail_wh_gpt+trimul_t1_wstream+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb"

TA_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
TA_WS_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
T2_C5="tt_bio.trimul_tail:T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"

DD_ATTRS="${TA_C5};${T2_C5}"
M1_ATTRS="${TA_WS_C5};${T2_C5}"

# Note: T1_GOUT_FL=3 (NOT 4: writer.cpp static_assert forbids T1OR && T1_GOUT_FL >= 4).
# Note: Do NOT override T1_WS_QC / T1_WS_IL (breaks trimul_t1_ws on OpenDDE v2).
T1_FAST_ATTR="tt_bio.trimul_tail:T1_ZPRE=4,T1_FGD=4,T1_GOUT_FL=3,T1_PSIG_NOSTALL=True,T1_WFL=1,T1_LN_FUSED=3,T1_LN_BLK=4,T1_NB={(4,8,4):8,(8,16,8):8,(12,16,12):8,(16,32,16):8}"
T2_FAST_ATTR="tt_bio.trimul_tail:T2_LN_BLK=4,T2_LN_FAST=True,T2_LN_BATCH=True,T2_LN_FUSED=3,T2_SBW=4,T2_DROP_VAR=1,T2_RETILE_BATCH=1,T2_RT_ALIAS=1,T2PK_ROT=True"
TA_OPT_ATTR="tt_bio.triatt_ln:LN_BLK=4,R_PACE=4,L1_OUTS='b',MIN_FREE_L1=400000"

DD_TA_OPT_L="+triatt_head_groups+triatt_tail_free+triatt_tail_t_pipe"
M1_T1_OPT_L="+trimul_t1_gwrp4+trimul_t1_fgate+trimul_t1_wpair"

emit_pool() {
  local model="$1" name="$2" levers="$3" attrs="$4" extra_kv="$5"
  local arm_dir="${OUT_BASE}/${name}"
  local jfile="${POOL_DIR}/${PRIO}-whx-ddev2-mol1-w2-${name}.sh"
  local q_attrs
  q_attrs=$(printf '%q' "$attrs")
  local env_line="TT_BIO_TRIATT_STREAMING=1 TT_BIO_TRIATT_FAST_READ=1 TT_BIO_MOD_ATTRS=${q_attrs}"
  if [[ -n "$extra_kv" ]]; then
    env_line+=" ${extra_kv}"
  fi
  if [[ "$DRY" == "1" ]]; then
    echo "[$jfile] TREE=$TREE_DIR $env_line $PY perf/whx_ddev2_mol1_w2/run_knob.py --out $arm_dir --chip \$CHIP --model $model --arm ${name}:fast:trace:L=${levers} --inputs $INPUTS --samples $SAMPLES --warm $WARM"
    return 0
  fi
  mkdir -p "$POOL_DIR" "$OUT_BASE"
  cat > "$jfile" <<EOF
#!/usr/bin/env bash
# whx-ddev2-mol1-w2 Screen 10 ${name} (${SHA})
# mem: 24
# cap: 1500
set -u
ARM_DIR=$(printf '%q' "$arm_dir")
mkdir -p "\$ARM_DIR"
echo "START \$(date -u +%Y-%m-%dT%H:%M:%SZ) chip=\${CHIP:-?} name=${name} sha=${SHA}" > "\$ARM_DIR/meta.txt"
TREE=$(printf '%q' "$TREE_DIR") bash $(printf '%q' "$RUN_CELL") "\$CHIP" "\$ARM_DIR" 1200 -- env ${env_line} $(printf '%q' "$PY") perf/whx_ddev2_mol1_w2/run_knob.py --out "\$ARM_DIR" --chip "\$CHIP" --model $(printf '%q' "$model") --arm $(printf '%q' "${name}:fast:trace:L=${levers}") --inputs $(printf '%q' "$INPUTS") --samples $(printf '%q' "$SAMPLES") --warm $(printf '%q' "$WARM")
rc=\$?
echo "DONE rc=\$rc at=\$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "\$ARM_DIR/done" >> "\$ARM_DIR/meta.txt"
exit \$rc
EOF
  chmod +x "$jfile"
  echo "[queued] $jfile"
}

# OpenDDE v2 (6 arms)
emit_pool opendde-v2 s10_dd_w8       "${DD_BASE_L}+triatt_ln_w8+trimul_t2_w8" "$DD_ATTRS" ""
emit_pool opendde-v2 s10_dd_qkvg_sig "${DD_BASE_L}+dit_qkvg_sig" "$DD_ATTRS" ""
emit_pool opendde-v2 s10_dd_t1_fast  "$DD_BASE_L" "${DD_ATTRS};${T1_FAST_ATTR}" ""
emit_pool opendde-v2 s10_dd_t2_fast  "$DD_BASE_L" "${DD_ATTRS};${T2_FAST_ATTR}" ""
emit_pool opendde-v2 s10_dd_ta_opt   "${DD_BASE_L}${DD_TA_OPT_L}" "${DD_ATTRS};${TA_OPT_ATTR}" ""
emit_pool opendde-v2 s10_dd_stack10  "${DD_BASE_L}+triatt_ln_w8+trimul_t2_w8+dit_qkvg_sig${DD_TA_OPT_L}" "${DD_ATTRS};${T1_FAST_ATTR};${T2_FAST_ATTR};${TA_OPT_ATTR}" ""

# Mol-1 (6 arms)
emit_pool mol1 s10_m1_w8       "${M1_BASE_L}+triatt_ln_w8+trimul_t2_w8" "$M1_ATTRS" ""
emit_pool mol1 s10_m1_qkvg_sig "${M1_BASE_L}+dit_qkvg_sig" "$M1_ATTRS" ""
emit_pool mol1 s10_m1_t1_fast  "${M1_BASE_L}${M1_T1_OPT_L}" "${M1_ATTRS};${T1_FAST_ATTR}" ""
emit_pool mol1 s10_m1_t2_fast  "$M1_BASE_L" "${M1_ATTRS};${T2_FAST_ATTR}" ""
emit_pool mol1 s10_m1_ta_opt   "$M1_BASE_L" "${M1_ATTRS};${TA_OPT_ATTR}" ""
emit_pool mol1 s10_m1_stack10  "${M1_BASE_L}+triatt_ln_w8+trimul_t2_w8+dit_qkvg_sig${M1_T1_OPT_L}" "${M1_ATTRS};${T1_FAST_ATTR};${T2_FAST_ATTR};${TA_OPT_ATTR}" ""
