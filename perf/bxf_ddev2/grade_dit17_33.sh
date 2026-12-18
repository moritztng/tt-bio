#!/usr/bin/env bash
# bxf-ddev2: two-set grade of the DIT17 arm (main --fast + the 17-lever DiT set) at the SHIPPED sample
# shape, split by complex subset across chips. The BASE arm is NOT re-folded: grade_dit/s11-base and
# s512-base are already 44 reps of main --fast on this same tree, same seeds, same --samples 5 and the
# same shipped cap, so grade.py pairs against them directly.
set -u
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/grade_dit17
DIT="+dit_w8+dit_act_l1+dit_act_l1_tok+dit_bias8+dit_cond_l1+dit_cond_l1_b1+dit_cond_sh8+dit_cond_hifi2+dit_qkvf_h2+dit_sdpa_rd+dit_qsplit+dit_sig_bf16+dit_sig_cons+atom_adaln32+atom_kvw+atom_mod+atom_trans_gres"
SPEC="fastdit17:fast:L=${DIT}"
G1=9TH6,9W89,9W8A; G2=9TY2,9W3L,9LV4; G3=9LLG,28VJ,9HL2; G4=9DBP,9PCQ
launch() { nohup setsid bash "$L" "$1" "$2" "$SPEC" "$3" 5 def 3 > /dev/null 2>&1 & }
# s11 half, four chips
launch 0  s11-dit17/c0   "$G1"
launch 2  s11-dit17/c2   "$G2"
launch 11 s11-dit17/c11  "$G3"
launch 12 s11-dit17/c12  "$G4"
# s512 half, four chips (same complexes cropped to 512 tokens)
launch 13 s512-dit17/c13 "$(echo $G1 | sed 's/,/_512,/g; s/$/_512/')"
launch 24 s512-dit17/c24 "$(echo $G2 | sed 's/,/_512,/g; s/$/_512/')"
launch 26 s512-dit17/c26 "$(echo $G3 | sed 's/,/_512,/g; s/$/_512/')"
launch 31 s512-dit17/c31 "$(echo $G4 | sed 's/,/_512,/g; s/$/_512/')"
echo "grade_dit17 launched $(date -u +%FT%TZ)"
