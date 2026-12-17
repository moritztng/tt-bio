#!/bin/bash
# Screen of ttnn's device-wait policies on the serving cell (cfcb_512 B=8), three chips at once on .33:
#   chip A: eager trunk, arms cell+{spin,yield,pause,sleep,hybrid} ABBA in one process (spinwait.so loaded)
#   chip B: the same arms with the trunk replayed (+tt, 48 MiB trace region)
#   chip C: stock process (no knob, no shim), plain cell arm: the true default spin, for the "spin" arm's check
#   setsid nohup bash perf/bzg_hostspin/screen.sh TAG CHIP_A CHIP_B CHIP_C [ROUNDS] > /dev/null 2>&1 < /dev/null &
set -uo pipefail
TAG=$1; CA=$2; CB=$3; CC=$4; ROUNDS=${5:-2}
export BZG_DIR=/home/ttuser/bzg/bzg-hostspin
R=$BZG_DIR
cd "$(dirname "$(readlink -f "$0")")/../.."
POL=spin,yield,pause,sleep,hybrid
arms() { local m=$1 s="" p; for p in ${POL//,/ }; do s+="${s:+,}cell${m}+$p"; done; echo "$s"; }
SW=(env LD_PRELOAD=$R/spinwait.so TT_METAL_OPERATION_TIMEOUT_SECONDS=86400)
TIMEOUT_S=5400 "${SW[@]}" bash perf/bzg_hostcpu/run.sh "${TAG}_eager_c$CA" "$CA" perf/bzg_hostcpu/attrib.py \
  --rounds "$ROUNDS" --blocks 2 --arms "$(arms "")" --out "$R/out/${TAG}_eager_c$CA.json" &
A=$!
TIMEOUT_S=5400 METAL_CACHE=$R/metal-cache-tt TT_BIO_TRACE_REGION_MB=48 "${SW[@]}" bash perf/bzg_hostcpu/run.sh \
  "${TAG}_tt_c$CB" "$CB" perf/bzg_hostcpu/attrib.py \
  --rounds "$ROUNDS" --blocks 2 --arms "$(arms +tt)" --out "$R/out/${TAG}_tt_c$CB.json" &
B=$!
TIMEOUT_S=5400 METAL_CACHE=$R/metal-cache-c bash perf/bzg_hostcpu/run.sh "${TAG}_stock_c$CC" "$CC" \
  perf/bzg_hostcpu/attrib.py --rounds $((ROUNDS * 5)) --blocks 2 --arms cell --out "$R/out/${TAG}_stock_c$CC.json" &
C=$!
wait $A; ra=$?; wait $B; rb=$?
pkill -INT -f "${TAG}_stock_c$CC.json" ; sleep 30; pkill -9 -f "${TAG}_stock_c$CC.json"
wait $C
echo "eager rc=$ra tt rc=$rb end $(date -u +%FT%TZ)" >> "$R/out/${TAG}.done"
