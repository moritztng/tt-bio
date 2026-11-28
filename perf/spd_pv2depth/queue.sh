#!/bin/bash
# Writes this bet's pool jobs on a Galaxy pool box (run there): queue.sh <tree> [prio]
# Every job is one input at one depth, the normal arm then the fast arm, each its own process on the pool's chip.
# An arm that finished (OUT/DONE) is skipped, so a recalled job restarts where it stopped.
set -eu
T=$1 P=${2:-3}
R=~/spd/spd-bet-pv2depth; Q=~/spd/pool/queue
SPECS="tt_bio.protenix:Protenix.fold tt_bio.protenix:Protenix._trunk_stage tt_bio.protenix:Trunk.__call__ tt_bio.protenix:Trunk._msa tt_bio.protenix:Trunk._template tt_bio.tenstorrent:PairWeightedAveraging.__call__ tt_bio.tenstorrent:OuterProductMean.__call__ tt_bio.tenstorrent:Transition.__call__ tt_bio.tenstorrent:msa_update_chunks tt_bio.tenstorrent:msa_embed tt_bio.tenstorrent:msa_embed_chunks tt_bio.tenstorrent:msa_rows_device tt_bio.tenstorrent:msa_rows_table tt_bio.tenstorrent:PairformerLayer.__call__"
job() {  # name input data samples warm cap kind(wall|census)
  local n=$1 inp=$2 data=$3 s=$4 w=$5 cap=$6 kind=$7 f=$Q/$P-spd-bet-pv2depth-$1.sh
  { echo "# spd-bet-pv2depth $kind: protenix-v2 $inp data $(basename $data) samples $s, normal then fast, tree $(cat $T/TREE_SHA)"
    echo "# mem: 24"; echo "# cap: $((2 * cap + 300))"; echo "rc=0"
    for arm in normal fast:fast; do
      o=$R/out/$n-${arm%%:*}
      pre="python perf/spd/bench.py"; [ $kind = census ] && pre="python perf/spd/sections.py $SPECS --"
      echo "[ -f $o/DONE ] || { rm -rf $o; TREE=$T bash $R/run_cell.sh \$CHIP $o $cap -- $pre --out $o --chip \$CHIP --model protenix-v2 --arm $arm --inputs $inp --data $data --seed 101 --warm $w --samples $s && touch $o/DONE || rc=1; }"
    done; echo "exit \$rc"; } > $f.tmp && mv $f.tmp $f
}
D=~/spd-data S=$R/data35
job w-l512s l512 $S 1 3 1200 wall;   job w-l512d l512 $D 1 3 1800 wall
job w-c730s c730 $S 1 3 1500 wall;   job w-c730d c730 $D 1 3 2400 wall
job h-c730s c730 $S 5 3 1800 wall;   job h-c730d c730 $D 5 3 3000 wall
job c-l512s l512 $S 1 2 1200 census; job c-l512d l512 $D 1 2 1800 census
job c-c730s c730 $S 1 2 1500 census; job c-c730d c730 $D 1 2 2400 census
ls $Q | grep pv2depth
