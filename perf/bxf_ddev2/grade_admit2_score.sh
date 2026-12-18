#!/usr/bin/env bash
# bxf-ddev2: pull the admit-width (--samples 2) grade pair from .33 and score it on qb1's DockQ venv.
# RUN ON pc. No device time. Waits until the remote answers the literal FREE (an ssh error leaves the
# answer empty and the wait continues -- a `|| break` loop scored a still-folding tree once already).
set -u
SRC=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/grade_admit2
G=/home/ttuser/conf/kestrel/work/bxf-ddev2/grade_admit2
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
QB1=ttuser@tt-quietbox
NOPULL=${NOPULL:-0}
if [ "$NOPULL" != 1 ]; then
  for _ in $(seq 1 180); do
    st=$(~/.coworker/scripts/glx33.sh "pgrep -f \"[b]ench.py .*--out $SRC\" >/dev/null && echo BUSY || echo FREE" 2>/dev/null | tr -d '\r' | tail -1)
    [ "$st" = FREE ] && break
    sleep 60
  done
  ~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes "$QB1" "rm -rf $G; mkdir -p $G && tar xzf - -C $G" || exit 3
fi
ssh -o BatchMode=yes "$QB1" "SRC='$SRC' G='$G' WT='$WT' PY='$PY' bash -s" << "REMOTE"
set -u
cd "$WT" || exit 1
"$PY" - "$SRC" "$G" << "PYEOF"
import glob, sys
src, dst = sys.argv[1], sys.argv[2]
for p in glob.glob(f"{dst}/*/*/bench.jsonl"):
    s = open(p).read()
    open(p, "w").write(s.replace(src, dst))
print("rewrote paths")
PYEOF
PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$G/base-admit2" "$G/test-admit2" \
    --base fastnoactl1 --test fastmain --mode fast \
    --data /home/ttuser/spd-data --out "$G/report-admit2.md" > "$G/grade-admit2.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) grade admit2 rc=$rc" >> "$G/runs.txt"
REMOTE
