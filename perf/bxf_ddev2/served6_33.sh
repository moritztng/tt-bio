#!/usr/bin/env bash
# bxf-ddev2 on .33: the SERVED rate cell for OpenDDE v2 -- six distinct targets round-robin through
# ONE process, with the ttnn program cache cleared on every shape change (as shipped) and held
# (`--hold-program-cache`, measurement only). `opendde.py:1036` keys `program_cache_for` on the
# UNPADDED host feature shapes, so no two served targets share a signature and a real queue pays the
# clear on every fold. A page cell folds one target and never sees it.
# Held legs may fold wrong (tt-metal #45821): every rep's digest and pLDDT are in bench.jsonl.
# Usage: served6_33.sh CHIP <AB|BA> [samples] [cycles]
set -u
CHIP=$1 ORDER=${2:-AB} W=${3:-5} CYC=${4:-3}
L=/home/ttuser/bxf/ddev2-ditact/perf/bxf_ddev2/leg33.sh
export WT_OVERRIDE=/home/ttuser/bxf/ddev2-mainA
export OUTROOT=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/served6
SIX=28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512
IN=$SIX
for i in $(seq 2 "$CYC"); do IN=$IN,$SIX; done
i=0
for leg in $(echo "$ORDER" | grep -o .); do
  i=$((i+1))
  case "$leg" in
    A) EXTRA="" ;;                        # shipped: the clear fires on every target change
    B) EXTRA="--hold-program-cache" ;;    # ceiling: the cache survives the whole queue
    *) continue ;;
  esac
  bash "$L" "$CHIP" "w${W}_leg${i}${leg}_${ORDER}" "fastmain:fast" "$IN" "$W" def 0 \
      --no-coords $EXTRA
done
echo "$(date -u +%FT%TZ) SERVED6 LANE DONE chip=$CHIP order=$ORDER" >> "$OUTROOT/lane_c$CHIP.log"
