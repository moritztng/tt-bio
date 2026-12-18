#!/usr/bin/env bash
# bxf-ddev2: pull the DIT17 grade halves from .33 and score each against the base arm already pulled
# with grade_dit (same tree, same seeds, same --samples 5 at the shipped cap), on qb1's DockQ venv.
# RUN ON pc. No device time.
#
# Two defects fixed 2026-12-18T23:1xZ after the first run scored nothing:
#  1. the path rewrite was `open(p,"w").write(... for l in open(p))` -- python evaluates `open(p,"w")`
#     FIRST, truncating the file before the generator reads it, so every pulled bench.jsonl became
#     empty and grade.py crashed on an empty pose list. Read the whole file, THEN write.
#  2. the "wait for legs still writing" loop broke on ANY non-zero rc, including an ssh hiccup, so it
#     scored an s11 half that was still folding. Only an explicit FREE from the remote ends the wait.
set -u
SRC=/home/ttuser/bxf/ddev2-ditact/artifacts/bxf-ddev2/grade_dit17
G=/home/ttuser/conf/kestrel/work/bxf-ddev2/grade_dit17
B=/home/ttuser/conf/kestrel/work/bxf-ddev2/grade_dit
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
QB1=ttuser@tt-quietbox
NOPULL=${NOPULL:-0}

if [ "$NOPULL" != 1 ]; then
  for _ in $(seq 1 180); do
    st=$(~/.coworker/scripts/glx33.sh "pgrep -f \"[b]ench.py .*--out $SRC\" >/dev/null && echo BUSY || echo FREE" 2>/dev/null | tr -d '\r' | tail -1)
    [ "$st" = FREE ] && break          # ssh error -> empty st -> keep waiting, never score a live tree
    sleep 60
  done
  ~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes "$QB1" "rm -rf $G; mkdir -p $G && tar xzf - -C $G" || exit 3
fi

ssh -o BatchMode=yes "$QB1" "SRC='$SRC' G='$G' B='$B' WT='$WT' PY='$PY' bash -s" << "REMOTE"
set -u
cd "$WT" || exit 1
"$PY" - "$SRC" "$G" << "PYEOF"
import glob, sys
src, dst = sys.argv[1], sys.argv[2]
n = 0
for p in glob.glob(f"{dst}/*/*/bench.jsonl"):
    s = open(p).read()                       # read fully BEFORE opening for write
    open(p, "w").write(s.replace(src, dst))
    n += 1
print(f"rewrote {n} bench.jsonl")
PYEOF
for s in s11 s512; do
  PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$B/${s}-base" "$G/${s}-dit17" \
      --base fastbase --test fastdit17 --mode fast \
      --data /home/ttuser/spd-data --out "$G/report-${s}.md" > "$G/grade-${s}.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) grade $s rc=$rc" >> "$G/runs.txt"
done
REMOTE
