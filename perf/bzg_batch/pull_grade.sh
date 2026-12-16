#!/usr/bin/env bash
# Pull the paired b1/b8 grade run off the Galaxy and grade it on pc.
#   bash perf/bzg_batch/pull_grade.sh [run1]
# .33 is two ssh hops behind eqx-jump and our key does not open the inner hop, so rsync/scp cannot
# reach it: stream a tar through scripts/glx33.sh instead. Structures stay where tar puts them;
# grade.py falls back to <bench.jsonl dir>/<struct dir name> when the record's absolute .33
# struct_dir does not exist locally.
set -euo pipefail
RUN=${1:-run1}
LOCAL=${LOCAL:-$HOME/.coworker/wt/bzg-batch-grade/out/$RUN}
REMOTE=/home/ttuser/bzg/bzg-batch-grade
DATA=${DATA:-$HOME/spd-data}
PY=${PY:-$HOME/pfm-accuracy-data/venv/bin/python}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
GLX=$HOME/.coworker/scripts/glx33.sh

mkdir -p "$LOCAL"
TGZ=$(mktemp /tmp/bzg-grade-XXXX.tgz)
bash "$GLX" "cd $REMOTE && tar czf - --exclude=mcache $RUN" > "$TGZ"
gzip -t "$TGZ"                      # a truncated stream must not look like a short run
[ "$(basename "$LOCAL")" = "$RUN" ] || { echo "LOCAL must end in /$RUN"; exit 2; }
tar xzf "$TGZ" -C "$(dirname "$LOCAL")"   # the tar's top level is $RUN
rm -f "$TGZ"
echo "folds pulled: $(cat "$LOCAL"/*/*/bench.jsonl 2>/dev/null | grep -c '"ev": "rep"' || true)"

"$PY" "$HERE/perf/spd/grade.py" "$LOCAL" --base b1 --test b8 --mode normal --data "$DATA" \
  --out "$LOCAL/grade_b1_b8.md" | tail -60
echo "report: $LOCAL/grade_b1_b8.md"
