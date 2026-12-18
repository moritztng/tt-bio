#!/usr/bin/env bash
# bxf-ddev2: pull the DIT17 grade halves from .33 and score each against the base arm already pulled
# with grade_dit (same tree, same seeds, same --samples 5 at the shipped cap), on qb1's DockQ venv.
# RUN ON pc. No device time. Waits out any leg still writing into the source tree.
set -u
SRC=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/grade_dit17
G=/home/ttuser/conf/kestrel/work/bxf-ddev2/grade_dit17
B=/home/ttuser/conf/kestrel/work/bxf-ddev2/grade_dit
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
QB1=ttuser@tt-quietbox
for _ in $(seq 1 120); do
  ~/.coworker/scripts/glx33.sh "pgrep -f \"[b]ench.py .*--out $SRC\" > /dev/null" || break
  sleep 60
done
~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes "$QB1" "mkdir -p $G && tar xzf - -C $G" || exit 3
ssh -o BatchMode=yes "$QB1" "SRC='$SRC' G='$G' B='$B' WT='$WT' PY='$PY' bash -s" << "REMOTE"
set -u
cd "$WT" || exit 1
"$PY" - "$SRC" "$G" << "PYEOF"
import glob, json, sys
src, dst = sys.argv[1], sys.argv[2]
for p in glob.glob(f"{dst}/*/*/bench.jsonl"):
    open(p, "w").write("".join(l.replace(src, dst) for l in open(p)))
PYEOF
for s in s11 s512; do
  PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$B/${s}-base" "$G/${s}-dit17" \
      --base fastbase --test fastdit17 --mode fast \
      --data /home/ttuser/spd-data --out "$G/report-${s}.md" > "$G/grade-${s}.log" 2>&1
  echo "$(date -u +%FT%TZ) grade $s rc=$?" >> "$G/runs.txt"
done
REMOTE
