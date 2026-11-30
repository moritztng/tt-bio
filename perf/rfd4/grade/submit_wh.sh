#!/bin/bash
# Queue one Wormhole quality arm on the .108 pool (prio 1): two cells, seeds 1010-1013 and
# 1110-1113, four designs a seed -> 32 designs, the n the RFD4 gate used.
#
#   submit_wh.sh <arm> <tree dir on the box> "<width args>" [TT_BIO_LEVERS value]
#
# Spec: 336 tokens in the 352 bucket, PD-L1 binder, thinking_medium. The arms graded so far:
#   ref   t00d10f67a9 (main)  "--batch 4 --lane-width 1"  four designs a batch, each its own B=1
#         trunk call: the shipped b1 recipe. It pairs design for design with a b4 arm, because
#         per_design noise is design_seed(seed, i) whatever the width (sampler.py, DesignRng).
#   l1    t0391dd574a         "--batch 4"                 the batched contraction (bmm_res at B>1)
#   psig  t5fa5509e63         "--batch 4" +trimul_t2_psig
#   fx    tb80f6d2c64         "--batch 4 --lane-width 1"  the HiFi2 hang fix at b1 (rfn-grade2)
#   fxb4  tb80f6d2c64         "--batch 4"                 the fix on top of L1
#   mfx    t457498adbd-fx     "--batch 4"                 main with L1, merged with the fix branch
#   mainb4 tb2938a23b2        "--batch 4"                 main itself after the fix landed
#   wstack   t59322df176      "--batch 4 --lane-width 1"  the Wormhole default candidate (L1 + fix +
#   wstackb4 t59322df176      "--batch 4"                 trimul_t1_fgmask + trimul_t2_psig in the set)
#   main2    t3a0c4e0b18      "--batch 4 --lane-width 1"  main with the stack landed
#   main2b4  t3a0c4e0b18      "--batch 4"
#   t1b8     t4f36fa9f73      "--batch 4 --lane-width 1" +trimul_t1b8_near  (rfn-wh-bytes' lever)
#   t1b8b4   t4f36fa9f73      "--batch 4" +trimul_t1b8_near
#   wb, wbb4 t4f36fa9f73      the same tree with the lever off, PARTS="a:1000" (digests against main2)
#   prt, prtb4 t07f1f924f3    +pair_recycle, PARTS="a:1000" (digests of rfn-wh-rest's later tip against prc, prcb4)
#   aw    tb45c84b16e        "--batch 4"                 the auto_width rule, width 4 at 336 (rfn-bh-lane)
#   awb   t7b20a865da        "--batch 4 --lane-width 2"  main at its served width 2
# ROW names the dir under ~/spd and the queue prefix. A cell is idempotent: it exits 0 on `done`
# and otherwise starts from an empty out dir, because a JapanFold recall can stop a run between
# staging a CIF and linking it, and the requeued run then dies on the leftover (mfx-b, 11-30).
# PARTS="b:1100" requeues one half.
set -eu
arm=$1 tree=$2 width=$3 lev=${4:+TT_BIO_LEVERS=$4 }
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=${ROW:-rfn-grade}
QNAME=${QNAME:-1-$ROW}
R=spd/$ROW
CACHE=/home/ubuntu/spd/bat-lever/cache
# The spec comes from the reference tree: a candidate tree on the box may carry tt_bio and
# perf/rfd4 only.
SPEC=/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml

ssh -o BatchMode=yes $BOX "mkdir -p ~/$R/out ~/$R/leases
  ln -sfn ~/spd/spd-orchestrator/run_cell.sh ~/$R/run_cell.sh
  test -f $tree/perf/rfd4/fair/run.py && test -f $SPEC"

for part in ${PARTS:-a:1000 b:1100}; do
  name=$arm-${part%:*} seed=${part#*:}
  cat > /tmp/$ROW-$name.sh <<CELL
# $ROW: RFD4 336 quality arm $name ($width), seed base $seed
# mem: 24
# cap: 1500
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
O=\$HOME/$R/out/$name
[ -f \$O/done ] && exit 0
rm -rf \$O
T=$tree
TREE=\$T bash \$HOME/$R/run_cell.sh \$CHIP \$O/cell 1500 -- \\
  env TT_BIO_CACHE=$CACHE BOLTZ_CACHE=$CACHE HF_HOME=$CACHE/huggingface ${lev}\\
  python \$T/perf/rfd4/fair/run.py --spec $SPEC --weights nvidia/RFD4-Proteina \\
    --out \$O --part wh --shared-box --max-foreign-cores 60 $width \\
    --batches 4 --max-attempts 4 --seed $seed || exit \$?
touch \$O/done
CELL
  scp -q /tmp/$ROW-$name.sh $BOX:/tmp/
  ssh -o BatchMode=yes $BOX "mv /tmp/$ROW-$name.sh ~/spd/pool/queue/$QNAME-$name.sh"
  echo "queued $QNAME-$name.sh"
done
