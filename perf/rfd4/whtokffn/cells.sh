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
# c3: c2 showed mm_gate (+6.7 ms) and attn_s4 (+1.7 ms) losing and only mm_gres (-4.0) + adaln_nn (-2.5)
# paying, so this cell measures the two winners as a pair and asks whether hifi2 turns the streamed
# attention into a win. reps=4: the arms under test are now 2-7 ms apart on a ~1 ms base drift.
mk c3_ab336b4_pair 1500 "336 b4 paired A/B: mm_gres+adaln_nn pair, hifi2 attention variants" \
  "--n 352 --real 336 --batch 4 --depth 3 --reps 4 --arms base_start,pair_win,attn_s2,pair_attn2,stack_h2,base_end"
# c5: op-level attribution for the two levers that lost in c2/c3 (fc_xg+swiglu vs mm_gate, and the
# streamed attention), plus site_cost on main's defaults. Runs no A/B: it asks where the loss is.
cat > "1-rfn-wh-tokffn-c5_diag.sh" <<CELL
# rfn-wh-tokffn: G3 op-level attribution on wk/rfn-wh-tokffn $SHA (336 b4 + 336 b1 micro, site_cost)
# mem: 40
# cap: 1500
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-tokffn; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/c5_diag
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell 1500 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtokffn/diag.py --weights nvidia/RFD4-Proteina --out \$o/result.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
mk c4_ab336b1 1200 "336 b1 paired A/B: bundle at batch 1" \
  "--n 352 --real 336 --batch 1 --depth 3 --reps 4 --arms base_start,stack_h4,stack_h2,base_end"
chmod +x 1-rfn-wh-tokffn-*.sh
