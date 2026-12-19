#!/bin/bash
# rfn-wh-tokffn (G3): restartable Wormhole lend-pool cells for .108.
# Usage: cells.sh OUTDIR SHA
# Writes 1-rfn-wh-tokffn-<cell>.sh; submit ONE at a time to .108:~/spd/pool/queue/.
# Each arm of ab.py writes result.json as it finishes, so a cell cut at its cap keeps the arms it measured.
set -eu
D=${1:?outdir}; SHA=${2:?sha}; mkdir -p "$D"; cd "$D"
mk() {  # name cap_s description ab-args
cat > "1-rfn-wh-tokffn-$1.sh" <<CELL
# rfn-wh-tokffn: G3 token-track fusion on wk/rfn-wh-tokffn $SHA, $3
# mem: 40
# cap: $2
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-tokffn; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$1
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $2 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtokffn/ab.py $4 --weights nvidia/RFD4-Proteina --out \$o/result.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
# c2: per-lever + bundle at 336 b4. First cell on a new kernel set, so the cap carries JIT compile of the
# streamed attn / mm_gate / rms_adaln programs on top of 7 arms x (build + 2 warm + 3 timed) at ~1.26 s/call.
mk c2_ab336b4 1500 "336 b4 paired A/B: per-lever + tok_ffn_attn_fuse bundle" \
  "--n 352 --real 336 --batch 4 --depth 3 --reps 3 --arms base_start,mm_gate,mm_gres,adaln_nn,attn_s4,stack_h4,base_end"
# c3: the hifi2 / f16 precision variants and the 336 b1 shape, queued only once c2 shows a win.
mk c3_ab336b4_prec 1200 "336 b4 paired A/B: hifi2 + f16 variants of the bundle" \
  "--n 352 --real 336 --batch 4 --depth 3 --reps 3 --arms base_start,attn_s2,stack_h2,stack_h2_f16,base_end"
mk c4_ab336b1 1200 "336 b1 paired A/B: bundle at batch 1" \
  "--n 352 --real 336 --batch 1 --depth 3 --reps 4 --arms base_start,stack_h4,stack_h2,base_end"
chmod +x 1-rfn-wh-tokffn-*.sh
