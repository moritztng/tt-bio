#!/bin/bash
# mkcells.sh TREE_SHA TAG SIZE BATCH BUDGET_S STALL_S CAP_S FIRST LAST [ENV...]  (run on the Galaxy box)
# Queue soak cells FIRST..LAST of one arm on spd-galaxy's pool at prio 1. A cell is one fresh process on whichever
# lent chip frees; each attempt writes its own directory ~/spd/rfn-batchhang/out/<TAG>-<SIZE>b<BATCH>-<n>.<epoch>.
# SOAK_ARGS in this script's environment is appended to soak.py's arguments (--rendezvous DIR N, --no-b1).
sha=$1 tag=$2 size=$3 b=$4 budget=$5 stall=$6 cap=$7 first=$8 last=$9; shift 9
R=$HOME/spd/rfn-batchhang; mkdir -p $R/stage $R/out
for n in $(seq $first $last); do
  cell=$tag-${size}b$b-$n; f=$R/stage/1-rfn-batchhang-$cell.sh
  cat > $f <<CELL
# rfn-batchhang: RFD4 batched-call soak, tree $sha, $size tokens batch $b, cell $n
# mem: 12
# cap: $cap
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/spd/rfn-batchhang; T=\$R/trees/t$sha; P=\$HOME/spd/bat-lever; o=\$R/out/$cell.\$(date +%s)
mkdir -p \$o; echo \$CHIP > \$o/chip
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $cap -- env $* TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf bash \$R/soak_cell.sh \$o $stall -- python \$R/soak.py --spec \$R/inputs/pdl1-$size.yaml --weights nvidia/RFD4-Proteina --batch $b --budget-s $budget --out \$o ${SOAK_ARGS:-}
r=\$?; echo \$r > \$o/rc; exit \$r
CELL
  mv $f ~/spd/pool/queue/
done
