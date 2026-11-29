#!/bin/bash
# glue/call_prof.py on a lent Galaxy chip: the per-site device profile of one RFD4 network call, on the box's Tracy
# build (~/spd/spd-census/tt-metal, v0.68.0, the serving wheel's version). Run it inside a pool cell (run_cell.sh
# holds the chip flock and samples the AICLK).
#   wh_call_prof.sh OUT TREE N
# A private profiler dir and kernel cache per try, and the metal overlay at a new path on a retry: the profiler keys
# device zones by a 16-bit hash of "name,file,line" and throws on a collision (perf/spd_census/run.sh has the history).
set -uo pipefail
OUT=$1; TREE=$2; N=$3
B=$HOME/spd/spd-census; M=$B/tt-metal
export TT_METAL_HOME=$M PYTHONPATH=$TREE:$TREE/perf:$M/ttnn:$M/tools:$M
# Tracy's capture binary needs libcapstone.so.4 and libtbb.so.12, which the box lacks: `apt-get download` + `dpkg -x`
# into ~/spd/rfn-census/syslib. One capture port per chip, so cells on two chips do not share 8086.
export LD_LIBRARY_PATH=$M/build_Release/lib:$B/syslib:$HOME/spd/rfn-census/syslib TT_METAL_LOGS_PATH=$OUT/tt-logs
mkdir -p "$OUT"; cd "$TREE"
for try in 0 1 2; do
  raw=/dev/shm/rfn-census-prof-$N-$$-$try
  export TT_METAL_PROFILER_DIR=$raw TT_METAL_CACHE=$OUT/cache$try XDG_CACHE_HOME=$OUT/xdg$try
  rm -rf "$raw"; mkdir -p "$TT_METAL_CACHE"
  echo "start try $try $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
  timeout 1500 python3 -m tracy -r -t $((8200 + TT_VISIBLE_DEVICES)) --no-op-info-cache -o "$raw" --op-support-count 40000 -- \
    "$TREE/perf/rfd4/glue/call_prof.py" --weights nvidia/RFD4-Proteina --n "$N" --out "$OUT/run.json" > "$OUT/prof$try.log" 2>&1
  rc=$?; echo "PROF EXIT $rc $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
  csv=$(ls -t "$raw"/reports/*/ops_perf_results_*.csv 2>/dev/null | head -1)
  [ -n "$csv" ] && cp "$csv" "$OUT/ops.csv"
  rm -rf "$raw" "$TT_METAL_CACHE" "$XDG_CACHE_HOME"
  grep -q "hashes are colliding" "$OUT/prof$try.log" || break
done
[ -f "$OUT/ops.csv" ] || exit 1
python3 perf/rfd4/e2e/elt_prof_table.py "$OUT/ops.csv" --json "$OUT/table.json" > "$OUT/table.txt"
python3 perf/rfd4/glue/op_table.py "$OUT" --call > "$OUT/ops_by_family.txt"
python3 perf/rfd4/glue/gaps.py "$OUT" > "$OUT/gaps.txt"
exit $rc
