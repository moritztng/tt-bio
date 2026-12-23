#!/usr/bin/env bash
# Screen 18 (reuses deployed tree t8e5e3cc2f1 — zero code changes, pure lever/knob A/B):
# Targets the exact top sinks revealed by S17 synced stage censuses:
#   OpenDDE v2 (98.43s): TriAtt 30.69s, token_dit 20.16s, TriMul 20.06s, Transition 10.56s, denoise non-dit 3.95s
#   Mol-1     (125.54s): TriMul 32.47s, TriAtt 32.42s, token_dit 15.67s, Transition 14.45s, OPM 7.10s, PWA 4.96s
#
# OpenDDE v2 (4 arms):
#   s18_dd_dit        : +dit_fc12g_fpu+dit_qsplit (M1 DiT levers on DD's 20.16s token DiT)
#   s18_dd_ta_kvtrid  : WH_KV_TRID=True on triatt_sdpa_tail (DD's 30.69s TriAtt)
#   s18_dd_opmb8cfg   : +opm_b8cfg (activates opm_b8cfg on DD's opm_b8)
#   s18_dd_t1_go4     : T1_GOUT_FL=4 (already won on M1/EF2)
#
# Mol-1 (6 arms, all with +dit_qkvg_sig TT_BIO_WH_QKVG_384=1 which gave -0.20s in S17):
#   s18_m1_hifi2_only : +trimul_bres_hifi2 (DD has it, M1 uses HiFi3 on 32.47s TriMul)
#   s18_m1_t1x_only   : +trimul_t1_hrr+trimul_t1_il4+trimul_t1_wpair+trimul_t1_gwrp4+trimul_t2_wmc (DD levers, no fgate)
#   s18_m1_hifi2_t1   : both of the above combined
#   s18_m1_opmb8      : +opm_b8 (activates dead opm_b8cfg on M1's 7.10s OPM!)
#   s18_m1_ta_kvtrid  : +triatt_tail_pg + WH_KV_TRID=True (M1's 32.42s TriAtt)
#   s18_m1_dit_x      : +dit_fc123g+dit_qkvf_h4+dit_sig_bf16 (DD DiT levers on M1's 15.67s token DiT)
set -euo pipefail

SHA="${SHA:-8e5e3cc2f1}"
OUT_BASE="${OUT_BASE:-$HOME/whx/whx-ddev2-mol1-w2/out/s18_${SHA}}"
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
M1_BASE_L="+triatt_tail_zt+triatt_head_groups+triatt_tail_free+triatt_pack_grid+triatt_tail_t_pipe+triatt_ln_b8+triatt_ln_b8g+triatt_tail_wh_gpt+trimul_t1_wstream+trimul_t2pk+t2_wh_h3_m4+t2_sig_lut2+t2_ln_fold_gb+triatt_ln_w8+trimul_t2_w8+dit_qkvg_sig"

TA_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
TA_KVTRID_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8,WH_KV_TRID=True"
TA_WS_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8"
TA_WS_KVTRID_C5="tt_bio.triatt_ln:LN_MMRED_FAST=True,W_STREAM=True,WS_BUFS=2,MV_CACHE=True,BBLK=4;tt_bio.triatt_sdpa_tail:GATE_LUT2=True,WO_B8=True,READ_PACE=8,WH_KV_TRID=True"
T2_C5="tt_bio.trimul_tail:T2_STAGE_DBL=True,T2_RD_GZ=1,T2_PSIG_FIRST=True,T2_WOVERLAP=True,T2_WMC_512=True,T2_MV_CACHE=True,T2_XPACE=4,T2_GPACE=4,T2_WPACE=4"

DD_ATTRS="${TA_C5};${T2_C5}"
DD_KVTRID_ATTRS="${TA_KVTRID_C5};${T2_C5}"
M1_ATTRS="${TA_WS_C5};${T2_C5}"
M1_KVTRID_ATTRS="${TA_WS_KVTRID_C5};${T2_C5}"

WS_OPT_ATTR="tt_bio.pair_swiglu_ws:WH_PSILU_NOSTALL=True,WH_STAGGER=True,WH_MERGE_RD=True,WH_RD_PACE=2,WS_LN_FAST=True,WS_LN_BLK=4"
T1_FAST_ATTR="tt_bio.trimul_tail:T1_ZPRE=4,T1_FGD=4,T1_GOUT_FL=3,T1_PSIG_NOSTALL=True,T1_WFL=1,T1_LN_FUSED=3,T1_LN_BLK=4,T1_NB={(4,8,4):8,(8,16,8):8,(12,16,12):8,(16,32,16):8}"
T1_GO4_ATTR="tt_bio.trimul_tail:T1_ZPRE=4,T1_FGD=4,T1_GOUT_FL=4,T1_PSIG_NOSTALL=True,T1_WFL=1,T1_LN_FUSED=3,T1_LN_BLK=4,T1_NB={(4,8,4):8,(8,16,8):8,(12,16,12):8,(16,32,16):8}"

DD_QKVG_ENV="TT_BIO_WH_QKVG_DRAM=1 TT_BIO_WH_QKVG_M_BLK=5"
M1_QKVG_ENV="TT_BIO_WH_QKVG_384=1"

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
  local cmd_body
  cmd_body="$(printf '%q' "$PY") perf/whx_ddev2_mol1_w2/run_knob.py --out $(printf '%q' "$arm_dir") --chip \"\$CHIP\" --model $(printf '%q' "$model") --arm $(printf '%q' "${name}:fast:trace:L=${levers}") --inputs $(printf '%q' "$INPUTS") --samples $(printf '%q' "$SAMPLES") --warm $(printf '%q' "$WARM")"
  if [[ "$DRY" == "1" ]]; then
    echo "[$jfile] TREE=$TREE_DIR $env_line $cmd_body"
    return 0
  fi
  mkdir -p "$POOL_DIR" "$OUT_BASE"
  cat > "$jfile" <<EOF
#!/usr/bin/env bash
# whx-ddev2-mol1-w2 Screen 18 ${name} (${SHA})
# mem: 24
# cap: 1500
set -u
ARM_DIR=$(printf '%q' "$arm_dir")
mkdir -p "\$ARM_DIR"
echo "START \$(date -u +%Y-%m-%dT%H:%M:%SZ) chip=\${CHIP:-?} name=${name} sha=${SHA}" > "\$ARM_DIR/meta.txt"
TREE=$(printf '%q' "$TREE_DIR") bash $(printf '%q' "$RUN_CELL") "\$CHIP" "\$ARM_DIR" 1200 -- env ${env_line} ${cmd_body}
rc=\$?
echo "DONE rc=\$rc at=\$(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee "\$ARM_DIR/done" >> "\$ARM_DIR/meta.txt"
exit \$rc
EOF
  chmod +x "$jfile"
  echo "[queued] $jfile"
}

# OpenDDE v2 (4 arms)
emit_pool opendde-v2 s18_dd_dit        "${DD_BASE_L}+dit_fc12g_fpu+dit_qsplit" "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s18_dd_ta_kvtrid  "${DD_BASE_L}"                          "${DD_KVTRID_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s18_dd_opmb8cfg   "${DD_BASE_L}+opm_b8cfg"                "${DD_ATTRS};${WS_OPT_ATTR};${T1_FAST_ATTR}" "${DD_QKVG_ENV}"
emit_pool opendde-v2 s18_dd_t1_go4     "${DD_BASE_L}"                          "${DD_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${DD_QKVG_ENV}"

# Mol-1 (6 arms)
emit_pool mol1 s18_m1_hifi2_only "${M1_BASE_L}+trimul_bres_hifi2" "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
emit_pool mol1 s18_m1_t1x_only   "${M1_BASE_L}+trimul_t1_hrr+trimul_t1_il4+trimul_t1_wpair+trimul_t1_gwrp4+trimul_t2_wmc" "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
emit_pool mol1 s18_m1_hifi2_t1   "${M1_BASE_L}+trimul_bres_hifi2+trimul_t1_hrr+trimul_t1_il4+trimul_t1_wpair+trimul_t1_gwrp4+trimul_t2_wmc" "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
emit_pool mol1 s18_m1_opmb8      "${M1_BASE_L}+opm_b8"            "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
emit_pool mol1 s18_m1_ta_kvtrid  "${M1_BASE_L}+triatt_tail_pg"    "${M1_KVTRID_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
emit_pool mol1 s18_m1_dit_x      "${M1_BASE_L}+dit_fc123g+dit_qkvf_h4+dit_sig_bf16" "${M1_ATTRS};${WS_OPT_ATTR};${T1_GO4_ATTR}" "${M1_QKVG_ENV}"
