#!/bin/bash
# Screen 2: the eager cell on three chips at once, each one process ABBA over the same wait policies (spinwait.so):
# yield (= main, tt-bio sets TT_METAL_OPERATION_TIMEOUT_SECONDS=120), sleep with a 5 us nap, and hybrid waits that
# PAUSE for the first 1 ms / 5 ms of a wait before napping 20 us.
#   setsid nohup bash perf/bzg_hostspin/screen2.sh TAG ROUNDS CHIP... > /dev/null 2>&1 < /dev/null &
set -uo pipefail
TAG=$1; ROUNDS=$2; shift 2
export BZG_DIR=/home/ttuser/bzg/bzg-hostspin
R=$BZG_DIR
cd "$(dirname "$(readlink -f "$0")")/../.."
ARMS=${ARMS:-cell+yield,cell+sleep5,cell+hybrid1000,cell+hybrid5000}
P=()
for c in "$@"; do
  TIMEOUT_S=5400 METAL_CACHE=$R/metal-cache-$c LD_PRELOAD=$R/spinwait.so bash perf/bzg_hostcpu/run.sh "${TAG}_c$c" "$c" \
    perf/bzg_hostcpu/attrib.py --rounds "$ROUNDS" --blocks 2 --arms "$ARMS" --out "$R/out/${TAG}_c$c.json" &
  P+=($!)
done
rc=""; for p in "${P[@]}"; do wait "$p"; rc+=" $?"; done
echo "rc=$rc end $(date -u +%FT%TZ)" >> "$R/out/${TAG}.done"
