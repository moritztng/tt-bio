#!/bin/bash
# rfn-grade: queue the Wormhole b4 quality arms on the .108 pool (prio 1).
#
# Three arms, same seeds, same spec (336 tokens in the 352 bucket, PD-L1 binder, thinking_medium):
#   ref   main 00d10f67a9 at --batch 4 --lane-width 1: four designs a batch, each its own B=1 trunk
#         call, which is the shipped b1 recipe. It pairs design for design with the b4 arms, because
#         per_design noise is design_seed(seed, i) and does not depend on the width (sampler.py:364).
#   l1    candidate 0391dd574a at --batch 4: the batched contraction (bmm_res at B>1).
#   psig  5fa5509e63 (contains L1) at --batch 4 with TT_BIO_LEVERS=+trimul_t2_psig.
# Two cells an arm, seeds 1010-1013 and 1110-1113 -> 32 designs an arm, the n the RFD4 gate used.
# Each cell is idempotent: it exits 0 if its out dir carries `done`, so a JapanFold recall requeue
# does not double-append to runs.jsonl.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
R=spd/rfn-grade
CACHE=/home/ubuntu/spd/bat-lever/cache
SPEC=perf/dsfix/fixtures/rfd4_S336.yaml

ssh -o BatchMode=yes $BOX "mkdir -p ~/$R/out ~/$R/cells ~/$R/leases ~/$R/trees
  ln -sfn ~/spd/spd-orchestrator/run_cell.sh ~/$R/run_cell.sh
  for t in ~/spd/rfn-wh-pair/trees/t00d10f67a9 ~/spd/rfn-wh-pair/trees/t0391dd574a ~/spd/rfn-wh-tail/trees/t5fa5509e63; do
    ln -sfn \$t ~/$R/trees/\$(basename \$t); done
  ls -l ~/$R/trees/"

mk() {  # mk <name> <tree> <seed base> <width args>
  local name=$1 tree=$2 seed=$3 width=$4
  local lev=""
  case $name in psig*) lev="TT_BIO_LEVERS=+trimul_t2_psig ";; esac
  cat > /tmp/rfn-grade-$name.sh <<EOF
# rfn-grade: RFD4 336 b4 quality arm $name, seed base $seed
# mem: 24
# cap: 1500
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
O=\$HOME/$R/out/$name
[ -f \$O/done ] && exit 0
T=\$HOME/$R/trees/$tree
TREE=\$T bash \$HOME/$R/run_cell.sh \$CHIP \$O/cell 1500 -- \\
  env TT_BIO_CACHE=$CACHE BOLTZ_CACHE=$CACHE HF_HOME=$CACHE/huggingface ${lev}\\
  python \$T/perf/rfd4/fair/run.py --spec \$T/$SPEC --weights nvidia/RFD4-Proteina \\
    --out \$O --part wh --shared-box --max-foreign-cores 60 $width \\
    --batches 4 --max-attempts 4 --seed $seed || exit \$?
touch \$O/done
EOF
  scp -q /tmp/rfn-grade-$name.sh $BOX:/tmp/
  ssh -o BatchMode=yes $BOX "mv /tmp/rfn-grade-$name.sh ~/spd/pool/queue/1-rfn-grade-$name.sh"
  echo "queued 1-rfn-grade-$name.sh"
}

mk ref-a  t00d10f67a9 1000 "--batch 4 --lane-width 1"
mk ref-b  t00d10f67a9 1100 "--batch 4 --lane-width 1"
mk l1-a   t0391dd574a 1000 "--batch 4"
mk l1-b   t0391dd574a 1100 "--batch 4"
mk psig-a t5fa5509e63 1000 "--batch 4"
mk psig-b t5fa5509e63 1100 "--batch 4"
