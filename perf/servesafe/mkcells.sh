#!/bin/bash
# mkcells.sh TREE_SHA TIMEOUT_S KIND ARGS...   (run on the Galaxy box, queues one cell on spd-galaxy's pool at prio 1)
#   fold MODEL SIZE CAP_S      cold kernel cache, one cold and one warm fold (perf/of3_4xpd/xmodel_ab.py)
#   rfd4 SIZE BATCH CAP_S      one width-1 design call, then width BATCH calls for 60 s (rfn-batchhang's soak.py)
#   cmd NAME CAP_S CMD...      any harness of the tree on a cold kernel cache (embeddings, design cells)
#   stall SIZE BATCH CAP_S N   the same soak for 240 s on the box's shared kernel cache, for a tree that really hangs
# The cell runs with TT_METAL_OPERATION_TIMEOUT_SECONDS=TIMEOUT_S. rc 0 means no device wait went TIMEOUT_S without
# dispatch progress, so the longest legitimate wait at that size is under TIMEOUT_S; a "TIMEOUT: device timeout" in
# harness.log on a healthy chip means it is above. Each attempt writes ~/spd/rfn-servesafe/out/<cell>.<epoch>.
sha=$1 tmo=$2 kind=$3; shift 3
R=$HOME/spd/rfn-servesafe; mkdir -p $R/stage $R/out
case $kind in
  fold) cell=fold-$1-$2-t$tmo cap=$3 mem=32
        cmd="env TT_METAL_OPERATION_TIMEOUT_SECONDS=$tmo TT_METAL_CACHE=\$o/jit python perf/of3_4xpd/xmodel_ab.py --model $1 --tree \$T --size $2 --repeat 1 --label t$tmo --out \$o/result.json";;
  rfd4) cell=rfd4-$1b$2-t$tmo cap=$3 mem=16
        cmd="env TT_METAL_OPERATION_TIMEOUT_SECONDS=$tmo TT_METAL_CACHE=\$o/jit TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$B/soak.py --spec \$B/inputs/pdl1-$1.yaml --weights nvidia/RFD4-Proteina --batch $2 --budget-s 60 --out \$o";;
  stall) cell=stall-$1b$2-t$tmo-$4 cap=$3 mem=16   # a tree that still hangs (L1 c58b695bea + the backstop): batched calls for 240 s
        cmd="env TT_METAL_OPERATION_TIMEOUT_SECONDS=$tmo TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$B/soak.py --spec \$B/inputs/pdl1-$1.yaml --weights nvidia/RFD4-Proteina --batch $2 --budget-s 240 --out \$o";;
  cmd)  cell=$1-t$tmo cap=$2 mem=32; shift 2      # any harness of the tree; pass $T and $o single-quoted
        cmd="env TT_METAL_OPERATION_TIMEOUT_SECONDS=$tmo TT_METAL_CACHE=\$o/jit $*";;
  *) echo "unknown kind $kind" >&2; exit 2;;
esac
f=$R/stage/1-rfn-servesafe-$cell.sh
cat > $f <<CELL
# rfn-servesafe: $kind $*, tree $sha, device timeout $tmo s, cold kernel cache
# mem: $mem
# cap: $cap
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/spd/rfn-servesafe; T=\$R/trees/t$sha; B=\$HOME/spd/rfn-batchhang; P=\$HOME/spd/bat-lever; o=\$R/out/$cell.\$(date +%s)
mkdir -p \$o; echo \$CHIP > \$o/chip
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $cap -- $cmd
r=\$?; echo \$r > \$o/rc; rm -rf \$o/jit; exit \$r
CELL
mv $f ~/spd/pool/queue/
echo queued $cell
