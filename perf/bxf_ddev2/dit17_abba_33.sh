#!/usr/bin/env bash
# bxf-ddev2: in-lane bracket of the DIT17 arm against main --fast on ONE chip, legs back to back in a
# fixed order (campaign rule 1: a ratio from two separate parallel processes is not a reading, even on
# the same chip and clock). Usage: dit17_abba_33.sh <chip> <ABAB|BABA> [samples] [mps] [warm]
set -u
CHIP=$1 ORDER=${2:-ABAB} W=${3:-5} MPS=${4:-def} WARM=${5:-2}
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/dit17_abba
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
i=0
for leg in $(echo "$ORDER" | grep -o .); do
  i=$((i+1))
  case "$leg" in
    A) SPEC="abase:fast" ;;
    B) SPEC="bdit17:fast:L=${DIT}" ;;
    *) continue ;;
  esac
  bash "$L" "$CHIP" "w${W}m${MPS}_leg${i}${leg}_${ORDER}" "$SPEC" 9TH6_512 "$W" "$MPS" "$WARM"
done
