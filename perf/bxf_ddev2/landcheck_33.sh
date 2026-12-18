#!/usr/bin/env bash
# bxf-ddev2: verify the LANDED DIT17 block on the merge tree's own default (campaign rule 3).
# A leg = main --fast with the 17 levers switched OFF, B leg = main --fast as shipped. Same tree,
# same chip, legs back to back. Usage: landcheck_33.sh CHIP <ABAB|BABA> [samples] [mps] [warm]
set -u
CHIP=$1 ORDER=${2:-ABAB} W=${3:-5} MPS=${4:-def} WARM=${5:-2}
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export WT_OVERRIDE=/home/ttuser/bxf/ddev2-mainA
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/landcheck
OFF="-dit_w8-dit_act_l1-dit_act_l1_tok-dit_bias8-dit_cond_l1-dit_cond_l1_b1-dit_cond_sh8-dit_cond_hifi2-dit_qkvf_h2-dit_sdpa_rd-dit_qsplit-dit_sig_bf16-dit_sig_cons-atom_adaln32-atom_kvw-atom_mod-atom_trans_gres"
i=0
for leg in $(echo "$ORDER" | grep -o .); do
  i=$((i+1))
  case "$leg" in
    A) SPEC="aoff:fast:L=${OFF}" ;;
    B) SPEC="bmain:fast" ;;
    *) continue ;;
  esac
  bash "$L" "$CHIP" "w${W}m${MPS}_leg${i}${leg}_${ORDER}" "$SPEC" 9TH6_512 "$W" "$MPS" "$WARM"
done
