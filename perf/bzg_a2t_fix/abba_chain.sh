#!/bin/bash
# bzg-a2t-fix ABBA: B=8 cfcb_512, 4 locked pairs on chip 0, ungated tree (off) vs the same tree with the fixed
# dit_sparse_a2t on, AICLK polled during folds by ab_b8_fold.py. Starts after grade_chain.sh finishes.
set -u
R=/home/ttuser/bzg/bzg-a2t-fix; TREE=$R/tree; PY=/home/ttuser/bzg/env/bin/python
export TT_BIO_CACHE=/home/ttuser/bzg/cache BOLTZ_CACHE=/home/ttuser/bzg/cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
. /home/ttuser/bzg/bzg-main-grade/n0/perf/bzg_precision/pod_lib.sh
CLAIM_N0=$(wc -l < $CLAIM)   # only claim lines written after launch count, or 2026-11 history trips foreign()
until grep -q "GRADE CHAIN DONE\|STOPPED" $R/grade_chain.log 2>/dev/null; do sleep 60; done
[ -e $R/STOPPED ] && exit 3
why=$(foreign) && { echo "$(date -u +%FT%TZ) NOT LAUNCHING ABBA: $why"; exit 3; }
export TT_VISIBLE_DEVICES=0 TT_BIO_LEASE_CARDS=0 TT_BIO_LEASE_HOLDER=worker:bzg-a2t-fix TT_METAL_CACHE=$R/mcache/c0
mkdir -p $R/out
echo "$(date -u +%FT%TZ) === START 4-pair B=8 ABBA chip 0 ==="
cd $TREE && "$PY" perf/bzg_kl_diff3/ab_b8_fold.py --main-root "$TREE" --branch-root "$TREE" \
  --levers-on "+dit_sparse_a2t" --pairs 4 --batch 8 --max-load 14.0 --quiet-wait 420 --out $R/out/abba_a2t_c0.json &
ap=$!
while kill -0 $ap 2>/dev/null; do
  sleep 600 & wait $!
  if kill -0 $ap 2>/dev/null && why=$(foreign); then
    echo "$(date -u +%FT%TZ) STOP ABBA: $why"; echo "$why" > $R/STOPPED
    kill -INT $ap; sleep 15; kill -KILL $ap 2>/dev/null; exit 3
  fi
done
wait $ap; echo "$(date -u +%FT%TZ) === END ABBA rc=$? ==="
