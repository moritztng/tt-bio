#!/usr/bin/env bash
# Pull this row's grade off the Galaxy and grade both test arms on pc.
#   bash perf/bzg_firstblock/pull_fb.sh [run1]
# .33 is two ssh hops behind eqx-jump and our key does not open the inner hop, so rsync cannot reach it:
# stream a tar through scripts/glx33.sh. grade.py falls back to <bench.jsonl dir>/<struct dir name> when
# the record's absolute .33 struct_dir does not exist here.
set -euo pipefail
RUN=${1:-run1}
LOCAL=${LOCAL:-$HOME/.coworker/wt/bzg-firstblock-grade/out/$RUN}
REMOTE=/home/ttuser/bzg/bzg-firstblock-grade
DATA=${DATA:-$HOME/spd-data}
PY=${PY:-$HOME/pfm-accuracy-data/venv/bin/python}
HERE=$(cd "$(dirname "$0")/../.." && pwd)
GLX=$HOME/.coworker/scripts/glx33.sh

mkdir -p "$LOCAL"
TGZ=$(mktemp /tmp/bzg-fbgrade-XXXX.tgz)
bash "$GLX" "cd $REMOTE && tar czf - --exclude=mcache --exclude=cli $RUN" > "$TGZ"
gzip -t "$TGZ"                      # a truncated stream must not read as a short run
[ "$(basename "$LOCAL")" = "$RUN" ] || { echo "LOCAL must end in /$RUN"; exit 2; }
tar xzf "$TGZ" -C "$(dirname "$LOCAL")"
rm -f "$TGZ"
echo "folds pulled: $(cat "$LOCAL"/*/*/bench.jsonl 2>/dev/null | grep -c '"ev": "rep"' || true)"

for test in fixb1 fixb8; do
  [ -d "$LOCAL/$test" ] || continue
  "$PY" "$HERE/perf/spd/grade.py" "$LOCAL/mainb1" "$LOCAL/$test" --base mainb1 --test "$test" \
      --mode normal --data "$DATA" --out "$LOCAL/grade_mainb1_$test.md" | tail -40
  echo "report: $LOCAL/grade_mainb1_$test.md"
done
