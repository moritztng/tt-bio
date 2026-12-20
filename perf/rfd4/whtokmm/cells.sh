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

# c2: c1 said grid fill is not what binds (trans_dn and out ship a 0.50-fill block that beat every
# 0.917-fill block; fc_xg and qkvg paid for a bigger N_block). Both are the DRAM traffic term
# blocks * kt * (mb * in0_tile + nb * in1_tile), so this sweep ranks blocks by that instead, down to
# fill 0.25, and adds subblock, K-block and bfp8 activation/output arms on the lowest-traffic block.
sweep c2_wide336b4 900 "336 b4 traffic-ranked wide block sweep" \
  "--batch 4 --n 352 --reps 15 --wide"

# c3: the winning configs at batch 1 (mt 11), where the grid is much harder to fill. The lever has to
# hold at both batches or it ships a per-batch fork.
sweep c3_sweep336b1 900 "336 b1 narrow + wide sweep" \
  "--batch 1 --n 352 --reps 20 --wide"

# c4: trunk-call ABBA of `tok_mm_wide` (fc_xg + qkvg on the c2 winner (11, 4, 12, 1, 4)) at 336 b4, then the
# b1 smoke. b1 is mt 11, where no exact entry exists, so its arms must read identical: the smoke shows the
# lever is inert off its shape and that the trunk still runs there. One cell, two runs, each result written per
# arm. Asks the question c1/c2 could not: does the standalone -5.67 ms survive a pipelined trunk call?
cat > "1-rfn-wh-tokmm-c4_ab336.sh" <<CELL
# rfn-wh-tokmm: G3 tok_mm_wide trunk-call ABBA on wk/rfn-wh-tokmm $SHA, 336 b4 + b1 smoke
# mem: 40
# cap: 1500
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-tokmm; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/c4_ab336
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
E="TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtokmm/ab.py --weights nvidia/RFD4-Proteina --n 352 --real 336 --depth 3"
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell 1500 -- bash -c "cd \$o && env \$E --batch 4 --reps 4 --out \$o/b4.json && env \$E --batch 1 --reps 6 --out \$o/b1.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL

chmod +x 1-rfn-wh-tokmm-*.sh

# c7: the whole-design ABBA done PAIRED. The first attempt ran each arm as its own cell; two base cells on
# different chips 2.5 h apart differed by 0.40 s a batch where the lever is worth 0.34, so the arm-level
# comparison carried more drift than signal. This cell alternates base/wide eight times on ONE chip at one
# seed, so each neighbouring pair is a same-load difference and four pairs cancel the drift.
cat > "1-rfn-wh-tokmm-c7_pair336.sh" <<INNER
# rfn-wh-tokmm: paired whole-design 336 b4 ABBA, 8 alternating runs on one chip, tree $SHA
# mem: 24
# cap: 1900
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-tokmm; T=\$R/trees/t$SHA; C=\$HOME/japanfold/cache
o=\$R/out/c7pair; cell=\$R/out/c7_pair336
[ -f \$cell/ok ] && exit 0
mkdir -p \$o \$cell
TREE=\$T bash \$R/run_cell.sh \$CHIP \$cell/cell 1860 -- bash \$T/perf/rfd4/whtokmm/pair_run.sh \$o \$C
r=\$?; [ \$r = 0 ] && touch \$cell/ok; exit \$r
INNER
