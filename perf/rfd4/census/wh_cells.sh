#!/bin/bash
# Wormhole half of the RFD4 census: one pool cell per size and batch for a lent Galaxy box (spd-galaxy's pool).
#   wh_cells.sh OUTDIR [SHA]      writes 1-rfn-census-NN-<cell>.sh; copy them to the box and mv into ~/spd/pool/queue/
# Each cell is idempotent (out/<cell>/ok), runs under ~/spd/rfn-census/run_cell.sh (chip flock, AICLK into cell/aiclk.tsv).
set -eu
D=${1:?outdir}; SHA=${2:-7b891f9817}; mkdir -p "$D"; cd "$D"
mk() {  # seq name mem_gb cap_s description harness-and-args [extra env]
cat > "1-rfn-census-$1-$2.sh" <<CELL
# rfn-census: RFD4 warm designs on main $SHA, $5
# mem: $3
# cap: $4
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/spd/rfn-census; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$2
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $4 -- bash -c "cd \$R/inputs && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf ${7:-} python \$T/perf/rfd4/$6 --weights nvidia/RFD4-Proteina --out \$o"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
hs() { mk "$1" "hs$2" 60 "$3" "$2 tokens b1 host split (compile + 3 warm)" "e2e/host_split.py --spec pdl1-$2.yaml --designs 4 --seed 1010"; }
bt() { mk "$1" "b$3${4:+l$4}-$2" 90 "$5" "$2 tokens batch $3${4:+ lanes of $4}, 3 warm batches" \
  "fair/run.py --spec pdl1-$2.yaml --part wh --shared-box --max-foreign-cores 60 --quiet-timeout 60 --batch $3 ${4:+--lane-width $4} --batches 3 --max-attempts 4"; }
hs 01 352 1500; bt 02 352 4 "" 2400; bt 03 352 4 1 2400
hs 04 128 900; hs 05 256 1200; hs 06 512 2400
bt 07 128 4 "" 1200; bt 08 256 4 "" 1800; bt 09 512 4 1 3600
# Second set, the batch floor rfn-batchserve asked for: the widths a prod worker runs at 352 (auto_width 2), and where
# a batch stops being nearly free (128 at 2/8/16, 192 and 224 alone and at 4). Short caps: 352 at width 4 in one call
# ran 40 min without a warm batch.
bt 10 352 2 "" 900; bt 11 352 4 2 1200
bt 12 128 2 "" 900; bt 13 128 8 "" 900; bt 14 128 16 "" 900
hs 15 192 900; bt 16 192 4 "" 900; hs 17 224 900; bt 18 224 4 "" 900
# The 352 width-4 spin (D-rfn-36): the same call as cell 02 with every Python thread's stack dumped at minute 7 and 14.
# The box has no py-spy and ptrace_scope 1, so the dump comes from faulthandler through spin/sitecustomize.py.
mk 19 spin-b4-352 90 900 "352 tokens batch 4 in one call, stack dumps for the spin" \
  "fair/run.py --spec pdl1-352.yaml --part wh --shared-box --max-foreign-cores 60 --quiet-timeout 60 --batch 4 --batches 1 --max-attempts 1" \
  "PYTHONPATH=\$R/spin:\$T:\$T/perf RFN_SPIN_DUMP=\$o/stacks"
# Per-site device profile of one network call per size (wh_call_prof.sh, copied to ~/spd/rfn-census/ on the box).
pf() {
cat > "1-rfn-census-$1-prof$2.sh" <<CELL
# rfn-census: RFD4 per-site device profile on main $SHA, $2 tokens, one network call under the device profiler
# mem: 60
# cap: 1900
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/spd/rfn-census; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/prof$2
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell 1800 -- bash -c "TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface bash \$R/wh_call_prof.sh \$o \$T $2"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
pf 20 352; pf 21 128; pf 22 256; pf 23 512
