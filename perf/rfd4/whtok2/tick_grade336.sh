#!/bin/bash
# rfn-wh-token: once the 336 b4 ABBA part b has landed on pc, run the n=32 binder grade once.
# Guarded by a lock (the grade takes minutes, the tick fires every ~10 min) and a sentinel.
WT=/home/moritz/.coworker/wt/rfn-wh-token
SRC=/home/moritz/.coworker/state/rfn/whtok2/103
LOG=/home/moritz/.coworker/artifacts/rfn-wh-token/logs
OUT=/home/moritz/scratch/rfn-wh-token-grade
[ -f "$SRC/ab336b/cand-b/done" ] || exit 0
[ -f "$OUT/grade-n32.done" ] && exit 0
mkdir -p "$LOG"
exec 9>"$LOG/grade336.lock"
flock -n 9 || exit 0
timeout 1800 bash "$WT/perf/rfd4/whtok2/grade336.sh" > "$LOG/grade336-n32.log" 2>&1 \
  && grep -q '"n_designs": 32' "$OUT/grade-vs-base.json" && touch "$OUT/grade-n32.done"
exit 0
