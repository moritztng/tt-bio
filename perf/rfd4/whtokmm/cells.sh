#!/bin/bash
# rfn-wh-tokmm (G3): restartable Wormhole lend-pool cells for .108.
# Usage: cells.sh OUTDIR SHA
# Writes 1-rfn-wh-tokmm-<cell>.sh; submit ONE at a time to .108:~/spd/pool/queue/.
# mmsweep appends every arm to result.json.jsonl and skips arms already there, so a cell cut at its
# cap keeps what it measured and the next submission continues from where it stopped.
set -eu
D=${1:?outdir}; SHA=${2:?sha}; mkdir -p "$D"; cd "$D"

sweep() {  # name cap_s description args
cat > "1-rfn-wh-tokmm-$1.sh" <<CELL
# rfn-wh-tokmm: G3 token matmul config sweep on wk/rfn-wh-tokmm $SHA, $3
# mem: 24
# cap: $2
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-tokmm; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$1
[ -f \$o/ok ] && exit 0
mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $2 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtokmm/mmsweep.py $4 --out \$o/result.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}

# c1: the whole config landscape of the four token matmuls at 336-in-352 b4, standalone. No model
# load, no trunk call: operands are built from the shapes, so the cell is all signal and restartable
# arm by arm. Asks whether the ~38 of 107.1 TFLOP/s is block/grid (two shapes ship a block that
# fills 36 of 72 cores), K-block traffic, fidelity, or the launch+DRAM floor.
sweep c1_sweep336b4 900 "336 b4 standalone sweep of fc_xg / trans_dn / qkvg / out" \
  "--batch 4 --n 352 --reps 15"

# c2: the same landscape at batch 1 (mt 11), where the grid is much harder to fill. Only run once
# c1 has named the winners; the lever has to hold at both batches or it ships per-shape forks.
sweep c2_sweep336b1 900 "336 b1 standalone sweep" \
  "--batch 1 --n 352 --reps 20"

chmod +x 1-rfn-wh-tokmm-*.sh
