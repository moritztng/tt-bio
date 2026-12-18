#!/usr/bin/env bash
# bxf-ddev2: pull the .33 fast_grade run dirs to qb1 and score both s11 and s512 (--mode fast, --samples 5).
# RUN ON pc (reaches .33 via glx33.sh and qb1 via ssh).
# Usage: fast_grade_score.sh [--pull-only]
set -u
SRC=/home/ttuser/bxf/bxf-ddev2-xn8/artifacts/bxf-ddev2/fast_grade
G=/home/ttuser/conf/kestrel/work/bxf-ddev2/fast_grade
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
QB1=ttuser@tt-quietbox
~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes "$QB1" "mkdir -p $G && tar xzf - -C $G" || exit 3
[ "${1:-}" = --pull-only ] && exit 0
ssh -o BatchMode=yes "$QB1" SRC="$SRC" G="$G" WT="$WT" PY="$PY" bash -s << 'REMOTE'
set -u
cd "$WT" || exit 1
"$PY" - "$SRC" "$G" << 'PYEOF'
import glob, json, sys
src, dst = sys.argv[1], sys.argv[2]
for p in glob.glob(f"{dst}/*/*/bench.jsonl"):
    out = []
    for line in open(p):
        r = json.loads(line.replace(src, dst))
        if r.get("ev") == "rep" and not r.get("samples_conf") and r.get("metrics"):
            m = dict(r["metrics"])
            m.setdefault("rank", 0)
            r["samples_conf"] = [m]
        out.append(json.dumps(r))
    open(p, "w").write("\n".join(out) + "\n")
PYEOF
for s in s11 s512; do
  PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$G/${s}-base" "$G/${s}-cand" \
      --base fastbase --test fastnk_b8_ws --mode fast \
      --data /home/ttuser/spd-data --out "$G/report-${s}.md" > "$G/grade-${s}.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) grade $s rc=$rc" >> "$G/runs.txt"
done
REMOTE
