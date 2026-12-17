#!/bin/bash
# rfn-wh-census3: burned-seconds census of one served RFD4 design on Wormhole, today's main, at the G3 shape
# (336 tokens in the 352 bucket, b4, the engine's own width) and at 128 b8. Four pool cells for spd-galaxy's .108 pool:
#   hi<size>b<B>  e2e/host_idle.py: warm rows with featurise and CIF write, the card-idle gap per step split by owner,
#                 then one synced design for the pair-build and trunk device times. AICLK sampled inside engine.design.
#   oc<size>b<B>  spdm/opcensus.py: one depth-3 trunk call with every ttnn call timed between syncs, rolled up by
#                 kernel, plus the untimed call time beside it.
#   wh3_cells.sh OUTDIR SHA    writes 1-rfn-wh-census3-<cell>.sh; scp to the box and mv into ~/spd/pool/queue/
# Each cell is idempotent (out/<cell>/ok) and runs under ~/spd/rfn-wh-census3/run_cell.sh (chip flock, AICLK tsv).
set -eu
D=${1:?outdir}; SHA=${2:?sha}; mkdir -p "$D"; cd "$D"
S336=/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml
S128=/home/ubuntu/spd/rfn-census/inputs/pdl1-128.yaml
mk() {  # name cap_s description harness-and-args
cat > "1-rfn-wh-census3-$1.sh" <<CELL
# rfn-wh-census3: RFD4 on main $SHA, $3
# mem: 40
# cap: $2
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/spd/rfn-wh-census3; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$1
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $2 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/$4 --weights nvidia/RFD4-Proteina --out \$o/$5"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
mk hi336b4 2400 "336 b4 host_idle, 4 warm rows + 1 synced" "e2e/host_idle.py --spec $S336 --batch 4 --designs 5 --sync --seed 1010" hi
mk oc336b4 1500 "336 in 352 b4 opcensus, depth 3" "spdm/opcensus.py --n 352 --real 336 --batch 4 --depth 3" opcensus.json
mk hi128b8 1500 "128 b8 host_idle, 4 warm rows + 1 synced" "e2e/host_idle.py --spec $S128 --batch 8 --designs 5 --sync --seed 1010" hi
mk oc128b8 1200 "128 b8 opcensus, depth 3" "spdm/opcensus.py --n 128 --real 128 --batch 8 --depth 3" opcensus.json
