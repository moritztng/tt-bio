#!/usr/bin/env bash
# bxf-ddev2: move the .33 xn8 accuracy run dirs to qb1 and grade them there.
# RUN ON pc: .33 is two hops behind ~/.coworker/scripts/glx33.sh and is reachable from nowhere else,
# and qb1 is the only host with DockQ and the *_512 reference CIFs (a grade launched on .33 folds for an
# hour and then dies in scoring).
# Usage: xn8_grade_score.sh [--pull-only]
set -u
SRC=/home/ttuser/bxf/bxf-ddev2-xn8/artifacts/bxf-ddev2/xn8grade
G=/home/ttuser/conf/kestrel/work/bxf-ddev2/xn8grade
WT=/home/ttuser/.coworker/wt/bxf-ddev2
VENV=/home/ttuser/scratch/shipflow/venv-0779f25e2a62
QB1=ttuser@tt-quietbox
~/.coworker/scripts/glx33.sh "tar czf - -C $SRC ." | ssh -o BatchMode=yes $QB1 "mkdir -p $G && tar xzf - -C $G" || exit 3
[ "${1:-}" = --pull-only ] && exit 0
ssh -o BatchMode=yes $QB1 "export PATH=$VENV/bin:\$PATH; cd $WT || exit 1
for s in s11 s512; do
  PYTHONPATH=$WT python3 perf/spd/grade.py $G/\$s-base $G/\$s-xn8 --base xn8base --test xn8 \
      --mode normal --data /home/ttuser/spd-data --out $G/report-\$s.md >> $G/grade-\$s.log 2>&1
  echo \"\$(date -u +%FT%TZ) grade \$s rc=\$?\" >> $G/runs.txt
done"
