#!/bin/bash
# Pull a bench.py run directory off the Equinix Galaxy .33 and grade it on qb1.
#
# WHY THIS EXISTS: grading needs DockQ, which lives only in qb1's venv
# (/home/ttuser/tt-bio-dev/env), while .33 is where the folds are cheap to produce. There is no pull
# helper for .33 and no direct route to it: scripts/glx33.sh is the only sanctioned path, and it runs a
# command there and streams stdout back. So we tar the run directory to stdout and catch it here.
#
# RUN THIS ON pc (where ~/.coworker/scripts/glx33.sh lives), not on qb1 and not on .33.
#
#   pull_glx33_grade.sh <run-dir-name> <base-arm> <test-arm> <normal|fast> [inputs-label]
#
# e.g. pull_glx33_grade.sh glx33_grade_fast_s512_c6 fbase ftest fast
#
# Only .cif, bench.jsonl and .log are moved: the .pt coordinate dumps are several times the size and
# the grader does not read them (a 408 MB run directory ships as 113 MB).
set -euo pipefail

RUN=${1:?run directory name under artifacts/bxf-mol1 on .33}
BASE=${2:?base arm}
TEST=${3:?test arm}
MODE=${4:?normal|fast}

GLX=${GLX33:-$HOME/.coworker/scripts/glx33.sh}
REMOTE_ART=/home/ttuser/bxf/bxf-mol1/artifacts/bxf-mol1
QB1=${QB1:-ttuser@tt-quietbox}
QB1_WT=${QB1_WT:-/home/ttuser/.coworker/wt/bxf-mol1}
DEST_REL=artifacts/bxf-mol1/fromglx33
STAGE=$(mktemp -d /tmp/mol1_xfer.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT

echo "[1/4] streaming $RUN off .33 (cif + bench.jsonl + log only)"
"$GLX" "cd $REMOTE_ART && find $RUN \\( -name '*.cif' -o -name bench.jsonl -o -name '*.log' \\) | tar czf - -T -" \
    > "$STAGE/run.tgz"
ls -la "$STAGE/run.tgz"

echo "[2/4] copying to qb1"
scp -q "$STAGE/run.tgz" "$QB1:/tmp/$RUN.tgz"

echo "[3/4] unpacking under $DEST_REL"
ssh "$QB1" "mkdir -p $QB1_WT/$DEST_REL && cd $QB1_WT/$DEST_REL && tar xzf /tmp/$RUN.tgz && rm -f /tmp/$RUN.tgz && wc -l $RUN/$BASE/bench.jsonl $RUN/$TEST/bench.jsonl"

echo "[4/4] grading ($MODE) on qb1, detached; report lands in $DEST_REL/grade_$RUN.md"
ssh "$QB1" "cd $QB1_WT && (setsid nohup timeout 7200 /home/ttuser/tt-bio-dev/env/bin/python perf/spd/grade.py \
    $DEST_REL/$RUN/$BASE $DEST_REL/$RUN/$TEST --base $BASE --test $TEST --mode $MODE \
    --data /home/ttuser/spd-data --out $DEST_REL/grade_$RUN.md > $DEST_REL/grade_$RUN.log 2>&1 &); sleep 2; echo launched"

echo "done: ssh $QB1 'tail -40 $QB1_WT/$DEST_REL/grade_$RUN.md'"
