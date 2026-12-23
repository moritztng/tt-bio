#!/usr/bin/env bash
# Screen 15:
# Unlock bres_t2_fuse (3,264 DD calls / 6,360 M1 calls!) via trimul_t1b8(+il16+near) on WH.
# S12 BRES_T2_FUSE_SKIP proved every single 512x512 trimul call skipped ONLY because a_chunk/b_chunk were BF16.
# Also isolate trimul_t1b8 alone vs trimul_t1b8 + trimul_bres_t2_fuse (default vs hifi3), plus M1 with qkvg_384_8x8.
set -euo pipefail

SHA="${SHA:-db621b2a83}"
OUT_BASE="${OUT_BASE:-$HOME/whx/whx-ddev2-mol1-w2/out/s15_${SHA}}"
TREE_DIR="${TREE_DIR:-$HOME/whx/whx-ddev2-mol1-w2/trees/t${SHA}}"
POOL_DIR="${POOL_DIR:-$HOME/spd/pool/queue}"
RUN_CELL="${RUN_CELL:-/home/ubuntu/spd/spd-orchestrator/run_cell.sh}"
PY="${PY:-/home/ubuntu/japanfold/venv/bin/python3}"
PRIO="${PRIO:-2}"
DRY="${DRY:-0}"
INPUTS="${INPUTS:-9TH6_512}"
SAMPLES="${SAMPLES:-5}"
WARM="${WARM:-2}"

DD_BASE_L="+trimul_t1_wstream+ws_lut2+triatt_tail_pg+triatt_tail_zt+trimul_t1_gwrp4+trimul_t1_fgate+trimul_t1_wpair+triatt_tail_wh_gpt+triatt_ln_b8+triatt_ln_b8g+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb+triatt_ln_w8+trimul_t2_w8+dit_qkvg_sig"
M1_BASE_L="+triatt_tail_zt+triatt_head_groups+triatt_tail_free+triatt_pack_grid+triatt_tail_t_pipe+triatt_ln_b8+triatt_ln_b8g+triatt_tail_wh_gpt+trimul_t1_wstream+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb+triatt_ln_w8+trimul_t2_w8"

TA_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
TA_WS_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
T2_C5="tt_bio.trimul_tail:T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"

DD_ATTRS="${TA_C5};${T2_C5}"
M1_ATTRS="${TA_WS_C5};${T2_C5}"

WS_OPT_ATTR="tt_bio.pair_swiglu_ws:WH_PSILU_NOSTALL=True,WH_STAGGER=True,WH_MERGE_RD=True,WH_RD_PACE=2,WS_LN_FAST=True,WS_LN_BLK=4"
T1_FAST_ATTR="tt_bio.trimul_tail:T1_ZPRE=4,T1_FGD=4,T1_GOUT_FL=3,T1_PSIG_NOSTALL=True,T1_WFL=1,T1_LN_FUSED=3,T1_LN_BLK=4,T1_NB={(4,8,4):8,(8,16,8):8,(12,16,12):8,(16,32,16):8}"
T1_GO4_ATTR="tt_bio.trimul_tail:T1_ZPRE=4,T1_FGD=4,T1_GOUT_FL=4,T1_PSIG_NOSTALL=True,T1_WFL=1,T1_LN_FUSED=3,T1_LN_BLK=4,T1_NB={(4,8,4):8,(8,16,8):8,(12,16,12):8,(16,32,16):8}"

DD_QKVG_ENV="TT_BIO_WH_QKVG_DRAM=1 TT_BIO_WH_QKVG_M_BLK=5"
T1B8_L="+trimul_t1b8+trimul_t1b8_il16+trimul_t1b8_near"
BT2_L="+trimul_bres_t2_fuse"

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
# whx-ddev2-mol1-w2 Screen 15 ${name} (${SHA})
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

# OpenDDE v2 (5 arms): baseline = s14_dd_qkvg_sig (98.60s!)
emit_pool opendde-v2 s15_dd_base          "${DD_BASE_L}"                     "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s15_dd_t1b8          "${DD_BASE_L}${T1B8_L}"            "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s15_dd_t1b8_bt2      "${DD_BASE_L}${T1B8_L}${BT2_L}"    "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s15_dd_t1b8_bt2_h3   "${DD_BASE_L}${T1B8_L}${BT2_L}"    "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV} BRES_T2_P1_FID=hifi3 BRES_T2_P2_FID=hifi3"
emit_pool opendde-v2 s15_dd_t1b8_bt2_no_t2w8 "${DD_BASE_L}${T1B8_L}${BT2_L}-trimul_t2_w8" "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV} BRES_T2_P1_FID=hifi3 BRES_T2_P2_FID=hifi3"

# Mol-1 (5 arms): baseline = s13_m1_w8_t1_go4 (120.77s) / s14_m1_base (122.10s)
emit_pool mol1 s15_m1_base                "${M1_BASE_L}"                     "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" ""
emit_pool mol1 s15_m1_t1b8                "${M1_BASE_L}${T1B8_L}"            "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" ""
emit_pool mol1 s15_m1_t1b8_bt2            "${M1_BASE_L}${T1B8_L}${BT2_L}"    "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" ""
emit_pool mol1 s15_m1_t1b8_bt2_h3         "${M1_BASE_L}${T1B8_L}${BT2_L}"    "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "BRES_T2_P1_FID=hifi3 BRES_T2_P2_FID=hifi3"
emit_pool mol1 s15_m1_t1b8_bt2_qkvg       "${M1_BASE_L}${T1B8_L}${BT2_L}+dit_qkvg_sig" "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "TT_BIO_WH_QKVG_384=1 BRES_T2_P1_FID=hifi3 BRES_T2_P2_FID=hifi3"
