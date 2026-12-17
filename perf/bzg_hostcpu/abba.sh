#!/bin/bash
# Step 3: locked 4-pair B=8 ABBA of the serving cell, A = per-uid conformer augmentation (main) vs B = batched
# augment_conformers, on chip 14, while chip 15 runs the cell loop the whole time as host load (32 chips share one
# host in production).
#   setsid nohup bash perf/bzg_hostcpu/abba.sh TAG > /dev/null 2>&1 < /dev/null &
set -uo pipefail
TAG=${1:-abba1}
R=/home/ttuser/bzg/bzg-hostcpu
cd "$(dirname "$(readlink -f "$0")")/../.."
TIMEOUT_S=7200 bash perf/bzg_hostcpu/run.sh "${TAG}_load_c15" 15 perf/bzg_hostcpu/attrib.py \
  --rounds 40 --blocks 2 --arms cell --out "$R/out/${TAG}_load_c15.json" &
L=$!
sleep 240   # let the load reach its steady loop before the first timed leg
TIMEOUT_S=7200 bash perf/bzg_hostcpu/run.sh "${TAG}_c14" 14 perf/bzg_hostcpu/attrib.py \
  --rounds 4 --blocks 2 --arms cell+oldaug,cell --timing-lock /tmp/bzg-timing.lock --max-load 10 --quiet-wait 900 \
  --out "$R/out/${TAG}_c14.json"
echo "abba rc=$? $(date -u +%FT%TZ)" >> "$R/out/${TAG}.done"
pkill -INT -f "${TAG}_load_c15 --rounds" ; sleep 30; pkill -9 -f "${TAG}_load_c15 --rounds"
wait "$L"
echo "load stopped $(date -u +%FT%TZ)" >> "$R/out/${TAG}.done"
