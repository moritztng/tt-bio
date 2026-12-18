#!/usr/bin/env bash
# bxf-ddev2: pull a .33 grade pair to qb1 and score both sets there (qb1 has the DockQ venv, .33 does not).
# RUN ON pc: it reaches .33 through glx33.sh and qb1 over ssh. No device time.
# Usage: grade_pull_score.sh SRC_ON_33 DEST_ON_QB1 BASE_ARM TEST_ARM BASE_SUFFIX TEST_SUFFIX [SETS...]
#   dirs are <SRC>/<set>-<suffix>/c<chip>/bench.jsonl ; SETS default "s11 s512"
# It first waits out any bench still writing into SRC: a complex missing from one arm grades INSUFFICIENT.
# NOPULL=1 scores an already-pulled tree (no .33 traffic).
set -u
SRC=$1 G=$2 BASE=$3 TEST=$4 BSUF=$5 TSUF=$6; shift 6
SETS=${*:-"s11 s512"}
WT=/home/ttuser/.coworker/wt/bxf-ddev2
PY=/home/ttuser/tt-bio-dev/env/bin/python3
QB1=ttuser@tt-quietbox
if [ -z "${NOPULL:-}" ]; then
  # the remote must ANSWER "FREE": an ssh hiccup used to return non-zero and break the wait, which
  # scored a tree that still had a leg folding into it (2026-12-18).
  for _ in $(seq 1 180); do
    st=$(~/.coworker/scripts/glx33.sh "pgrep -f \"[b]ench.py .*--out $SRC\" >/dev/null && echo BUSY || echo FREE" 2>/dev/null | tr -d '\r' | tail -1)
    [ "$st" = FREE ] && break
    sleep 60
  done
  ~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes "$QB1" "mkdir -p $G && tar xzf - -C $G" || exit 3
fi
# every assignment is quoted in ONE remote word: `ssh host SETS=s11 s512 bash` runs s512 as a command.
ssh -o BatchMode=yes "$QB1" "SRC='$SRC' G='$G' WT='$WT' PY='$PY' BASE='$BASE' TEST='$TEST' BSUF='$BSUF' TSUF='$TSUF' SETS='$SETS' bash -s" << "REMOTE"
set -u
cd "$WT" || exit 1
# struct_dir paths inside the pulled jsonl still name the .33 tree
"$PY" - "$SRC" "$G" << "PYEOF"
import glob, json, sys
src, dst = sys.argv[1], sys.argv[2]
for p in glob.glob(f"{dst}/*/*/bench.jsonl"):
    out = []
    for line in open(p):
        r = json.loads(line.replace(src, dst))
        if r.get("ev") == "rep" and not r.get("samples_conf") and r.get("metrics"):
            m = dict(r["metrics"]); m.setdefault("rank", 0)
            r["samples_conf"] = [m]
        out.append(json.dumps(r))
    open(p, "w").write("\n".join(out) + "\n")
PYEOF
for s in $SETS; do
  PYTHONPATH="$WT" "$PY" perf/spd/grade.py "$G/${s}-${BSUF}" "$G/${s}-${TSUF}" \
      --base "$BASE" --test "$TEST" --mode fast \
      --data /home/ttuser/spd-data --out "$G/report-${s}.md" > "$G/grade-${s}.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) grade $s rc=$rc" >> "$G/runs.txt"
done
REMOTE
