#!/usr/bin/env bash
# One mode, graded as soon as its two arms land, so the bucket's fate is known a turn earlier
# than the both-modes sentinel run. Writes nothing the sentinel depends on: score_bucket.sh
# still decides, on both modes, and this is only a read.
set -u
G=/home/moritz/.coworker/scripts/glx33.sh
R=/home/moritz/bxf-of3-grade
E=$R/early
PY=/home/moritz/pfm-accuracy-data/venv/bin/python
SET=${1:-s512}; MODE=${2:-fast}
[ $MODE = fast ] && P=f || P=n
L=$E/early-$SET-$MODE.log
mkdir -p $E
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }

say "pulling $SET-${P}base and $SET-${P}test"
$G "cd /home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33 && tar cz --exclude='coords_*.pt' $SET-${P}base $SET-${P}test" > $E/arms.tgz 2>>$L
tar xzf $E/arms.tgz -C $E || { say "untar failed"; exit 6; }
say "pulled $(du -sh $E/$SET-${P}base $E/$SET-${P}test | tr '\n' ' ')"
find $E -name bench.jsonl -print0 | xargs -0 -r sed -i \
  "s#/home/ttuser/bxf/bxf-of3/artifacts/bxf-of3/bgrade33#$E#g"

say "grading"
$PY $R/perf/spd/grade.py $E/$SET-${P}base $E/$SET-${P}test \
    --base ${P}base --test ${P}test --mode $MODE --data /home/moritz/spd-data \
    --out $E/grade-$SET-$MODE.md > $E/grade-$SET-$MODE.out 2>&1
say "rc=$? $(grep -hE '^SUMMARY:|^### VERDICT' $E/grade-$SET-$MODE.md $E/grade-$SET-$MODE.out 2>/dev/null | head -2 | tr '\n' ' ')"
say "done"
