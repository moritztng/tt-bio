#!/usr/bin/env bash
# bxf-of3: is the sampler-invariants carve-out a MOVE? Same leg, same card, same box, run against
# the tree before the commit and after it. The pLDDT must come back bit for bit identical; if it
# does not, the carve-out changed arithmetic and is not a move.
set -u
WT=/home/ttuser/.coworker/wt/bxf-of3
PRE=/home/ttuser/bxf-of3-pre
O=$WT/artifacts/bxf-of3/refparity
mkdir -p $O
cd $WT
git worktree add --detach $PRE HEAD~1 >> $O/lane.log 2>&1 || true
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bxf-of3
export TT_BIO_LEASE_TIMEOUT=3600
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for leg in pre:$PRE post:$WT; do
  tag=${leg%%:*}; tree=${leg#*:}
  echo "$(date -u +%FT%TZ) start $tag tree=$tree" >> $O/lane.log
  ( cd $tree && PYTHONPATH=$tree TT_METAL_CACHE=$tree/.metal-cache-c0 \
      timeout 1800 /home/ttuser/tt-bio-dev/env/bin/python3 perf/bxf_of3/unshared_cond.py --tree $tree --fast \
      --samples 4 --mps 4 --member-cond --stack cl_pad,plm,zij --reps 2 \
      --out $O/$tag.json ) > $O/$tag.log 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) end $tag rc=$rc plddt=$(python3 -c "import json,sys;print(json.load(open('$O/$tag.json'))['plddt'])" 2>/dev/null)" >> $O/lane.log
done
touch $O/DONE
