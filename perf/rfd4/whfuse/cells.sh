#!/bin/bash
# rfn-wh-fuse whole-design A/B cells for .108's lend pool: 336 tokens (352 bucket) at b4, compile + 2 warm batches
# through perf/rfd4/fair/run.py, base (today's levers) then TT_BIO_LEVERS=+trimul_t2pk, each its own cell (<= ~5 min
# a cell under the lend terms). A cell runs only once the kernel cell t2pk352b has reported the b4 T2PK bit-equal to
# permute_back_pk + T2; otherwise it exits 0 with out/<cell>/gated, so no chip time goes to a wrong kernel.
#   cells.sh OUTDIR SHA   writes 1-rfn-wh-fuse-<cell>.sh; copy them to .108:~/rfn/rfn-wh-fuse/pending/
# promote.sh (a tick.d job on pc) keeps at most one of the row's cells queued or running, in name order.
set -eu
D=${1:?outdir}; SHA=${2:?sha}; mkdir -p "$D"; cd "$D"
S336=/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml
mk() {  # name levers
cat > "1-rfn-wh-fuse-$1.sh" <<CELL
# rfn-wh-fuse: RFD4 336 b4 whole designs on tree $SHA, levers '$2'
# mem: 40
# cap: 900
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
export TT_VISIBLE_DEVICES=\$CHIP
R=\$HOME/rfn/rfn-wh-fuse; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$1
[ -f \$o/ok ] && exit 0
mkdir -p \$o
grep '"batch": 4' \$R/out/t2pk352b/t2pk.jsonl 2>/dev/null | grep -q '"bit_equal": true' || { touch \$o/gated; exit 0; }
[ -e \$o/runs.jsonl ] && mv \$o \$o.partial-\$(date +%s) && mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell 880 -- bash -c "cd \$o && TT_BIO_LEVERS='$2' TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/fair/run.py --spec $S336 --weights nvidia/RFD4-Proteina --out \$o --part wh --shared-box --batch 4 --batches 2 --seed 1010"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
mk d4a-base ""
mk d4b-t2pk "+trimul_t2pk"
