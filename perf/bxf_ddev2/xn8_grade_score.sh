#!/usr/bin/env bash
# bxf-ddev2: pull the .33 xn8 accuracy run dirs to qb1 and grade them there.
# .33 has neither DockQ nor the *_512 reference CIFs; qb1 has both. Run ON qb1.
# Usage: xn8_grade_score.sh   (after all four arms on .33 report rc=0)
set -u
G=$HOME/conf/kestrel/work/bxf-ddev2/xn8grade
SRC=/home/ttuser/bxf/bxf-ddev2-xn8/artifacts/bxf-ddev2/xn8grade
WT=/home/ttuser/.coworker/wt/bxf-ddev2
VENV=$HOME/scratch/shipflow/venv-0779f25e2a62
mkdir -p $G
rsync -a --info=stats1 -e "ssh -o BatchMode=yes" tt-galaxy33:$SRC/ $G/ || exit 3
export PATH=$VENV/bin:$PATH
cd $WT || exit 1
for set in s11 s512; do
  PYTHONPATH=$WT python3 perf/spd/grade.py $G/$set-base $G/$set-xn8 \
      --base xn8base --test xn8 --mode normal --data $HOME/spd-data \
      --out $G/report-$set.md >> $G/grade-$set.log 2>&1
  echo "$(date -u +%FT%TZ) grade $set rc=$?" >> $G/runs.txt
done
