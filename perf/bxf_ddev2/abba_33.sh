#!/usr/bin/env bash
# bxf-ddev2: generic in-lane bracket of ONE candidate arm against main --fast on ONE chip, legs run
# back to back in a fixed order (campaign rule 1: a ratio from two parallel processes is not a
# reading, even on the same chip and clock; and rule 2: bracket at the width the verdict is read at).
# Usage: abba_33.sh CHIP <ABAB|BABA> TAGPFX TESTSPEC [INPUTS] [SAMPLES] [MPS] [WARM]
#   TESTSPEC is the lever string only, e.g. "+dit_w8+atom_mod"; the base leg is always main --fast.
set -u
CHIP=$1 ORDER=${2:-ABAB} TAGPFX=$3 LEVERS=$4
INPUTS=${5:-9TH6_512} SAMPLES=${6:-5} MPS=${7:-def} WARM=${8:-2}
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/abba
i=0
for leg in $(echo "$ORDER" | grep -o .); do
  i=$((i+1))
  case "$leg" in
    A) SPEC="abase:fast" ;;
    B) SPEC="btest:fast:L=${LEVERS}" ;;
    *) continue ;;
  esac
  bash "$L" "$CHIP" "${TAGPFX}_leg${i}${leg}_${ORDER}" "$SPEC" "$INPUTS" "$SAMPLES" "$MPS" "$WARM"
done
