#!/bin/bash
# soak_cell.sh OUT STALL_S -- CMD...   run CMD (soak.py) and watch OUT/calls.jsonl from outside the process.
# No new line for STALL_S seconds is a hang: three py-spy --native dumps, tt-triage of the chip (spd-fasthang's kit,
# read-only), the stuck kernel named from its L1 text, OUT/hang written, then the process is killed. Exit 77 on a hang.
OUT=$1 STALL=$2; shift 3
KIT=$HOME/spd/spd-fasthang; PYSPY=$HOME/spd/rfn-census/tools/bin/py-spy
mkdir -p "$OUT"; touch "$OUT/calls.jsonl"
"$@" & PY=$!
trap 'kill -INT $PY 2>/dev/null; sleep 8; kill -KILL $PY 2>/dev/null' INT TERM
while kill -0 $PY 2>/dev/null; do
  sleep 5
  age=$(( $(date +%s) - $(stat -c %Y "$OUT/calls.jsonl") ))
  [ "$age" -lt "$STALL" ] && continue
  kill -0 $PY 2>/dev/null || break
  { date -u +%FT%TZ; echo "chip $TT_VISIBLE_DEVICES quiet ${age}s, last line:"; tail -1 "$OUT/calls.jsonl"; } > "$OUT/hang"
  for i in 1 2 3; do timeout 30 sudo -n $PYSPY dump --pid $PY --native > "$OUT/pyspy-$i.txt" 2>&1; sleep 3; done
  top -H -b -n1 -p $PY 2>/dev/null | head -14 > "$OUT/top.txt"
  grep "" /sys/class/tenstorrent/tenstorrent\!*/tt_aiclk 2>/dev/null > "$OUT/aiclk-at-hang.txt"
  ( cd $KIT/tm && TT_METAL_LOGS_PATH="$OUT/tmlogs" TRIAGE_NO_INSPECTOR_FW=$KIT/fwdbg \
      TRIAGE_KERNEL_CACHE=${TT_METAL_CACHE:-$HOME/japanfold/cache/tt-metal} TRIAGE_KERNEL_INDEX=$KIT \
      PYTHONUNBUFFERED=1 TRIAGE_DUMP_DIR="$OUT" PYTHONPATH= timeout 420 $KIT/xv/bin/python tools/tt-triage.py -vv --verbosity=5 \
      --print-script-times --disable-colors --disable-progress \
      --inspector-rpc-port=1 --inspector-log-path="$OUT/no-inspector" > "$OUT/triage.txt" 2>&1; echo "triage rc=$?" >> "$OUT/hang" )
  PYTHONPATH= timeout 120 $KIT/xv/bin/python $KIT/name_stuck_kernel.py "$OUT" > "$OUT/names.txt" 2>&1
  kill -INT $PY 2>/dev/null; sleep 8; kill -KILL $PY 2>/dev/null
  break
done
wait $PY; rc=$?
[ -f "$OUT/hang" ] && rc=77
exit $rc
