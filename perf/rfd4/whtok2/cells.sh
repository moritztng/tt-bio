#!/bin/bash
# rfn-wh-token (G3): <=5 min restartable Wormhole lend-pool cells for .108.
# Usage: cells.sh OUTDIR SHA
# Writes 1-rfn-wh-token-<cell>.sh; submit ONE at a time to .108:~/spd/pool/queue/ per lend-1218 terms.
set -eu
D=${1:?outdir}; SHA=${2:?sha}; mkdir -p "$D"; cd "$D"
mk() {  # name cap_s description args
cat > "1-rfn-wh-token-$1.sh" <<CELL
# rfn-wh-token: G3 token track on wk/rfn-wh-token2 $SHA, $3
# mem: 40
# cap: $2
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-token; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/$1
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell $2 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtok2/diag_and_ab.py $4 --weights nvidia/RFD4-Proteina --out \$o/result.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
}
mk c1_site336b4 300 "336 b4 unsynced site_cost + dispatch + trunk_trace" "--mode site_cost --n 352 --real 336 --batch 4 --depth 3 --reps 2"
mk c2_ab336b4   300 "336 b4 paired A/B token levers" "--mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 3 --arms base_start,exact_clean,adaln_packed,qkv_packed,adaln_w8,mm2d,attn_mask_fused,stack_eager,stack_w8_eager,base_end"
mk c3_site128b8 300 "128 b8 unsynced site_cost + dispatch + trunk_trace" "--mode site_cost --n 128 --real 128 --batch 8 --depth 3 --reps 2"
mk c4_ab128b8   300 "128 b8 paired A/B token levers + stack trace" "--mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 4 --arms base_start,exact_clean,adaln_packed,qkv_packed,adaln_w8,mm2d,stack_eager,stack_w8_eager,stack_traced,base_end"
mk c5_mm336b4   300 "336 b4 paired A/B tok_mm2d + clean token stacks" "--mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 4 --arms base_start,mm2d,exact_mm2d,exact_qkv_mm2d,exact_qkv_mm2d_mask,mm2d_adaln_w8,base_end"
mk c6_mm128b8   300 "128 b8 paired A/B tok_mm2d + clean token stacks" "--mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 5 --arms base_start,mm2d,exact_mm2d,exact_qkv_mm2d,mm2d_adaln_w8,exact_qkv_mm2d_traced,base_end"
mk c7_fpu336b4  300 "336 b4 paired A/B fast exact attn_mask_fused(blk4) + tok_rms_adaln + full clean stack" "--mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 4 --arms base_start,attn_mask_fused,rms_adaln,exact_qkv_mm2d_mask,mm2d_rms_adaln,full_clean,base_end"
mk c8_fpu128b8  300 "128 b8 paired A/B tok_rms_adaln + full clean stack" "--mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 5 --arms base_start,rms_adaln,mm2d_rms_adaln,base_end"
mk c10_v3_336b4 300 "336 b4 paired A/B zero-DRAM tail mask + rms_adaln_packed + clean_v3 (no mm2d)" "--mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 4 --arms base_start,attn_mask_fused,rms_adaln_packed,rms_adaln_packed_w8,clean_v3,clean_v3_w8,base_end"
mk c11_v3_128b8 300 "128 b8 paired A/B rms_adaln_packed + clean_v3 (no mm2d)" "--mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 5 --arms base_start,rms_adaln_packed,rms_adaln_packed_w8,clean_v3,clean_v3_w8,base_end"
mk c12_v4_336b4 300 "336 b4 paired A/B Qt=4+fast kernels + cond_bcast(presig) + clean_v4/v5_qkv/v5/v5_f16" "--mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 4 --row-const-cond --arms base_start,cond_bcast,clean_v4,clean_v5_qkv,clean_v5,clean_v5_f16,base_end"
mk c13_v4_128b8 300 "128 b8 paired A/B fast kernels(mv=8) + cond_bcast(presig) + clean_v4/v5_qkv/v5/v5_f16" "--mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 5 --row-const-cond --arms base_start,cond_bcast,clean_v4,clean_v5_qkv,clean_v5,clean_v5_f16,base_end"
cat > "1-rfn-wh-token-c9_micro.sh" <<CELL
# rfn-wh-token: G3 token track on wk/rfn-wh-token2 $SHA, 6-shape linear + non-linear micro-sweep at 336 b4 & 128 b8
# mem: 24
# cap: 300
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-token; T=\$R/trees/t$SHA; P=\$HOME/spd/bat-lever; o=\$R/out/c9_micro
[ -f \$o/ok ] && exit 0
[ -e \$o ] && mv \$o \$o.partial-\$(date +%s); mkdir -p \$o
TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell 300 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtok2/micro_sweep.py --out \$o/result.json"
r=\$?; [ \$r = 0 ] && touch \$o/ok; exit \$r
CELL
chmod +x 1-rfn-wh-token-*.sh
