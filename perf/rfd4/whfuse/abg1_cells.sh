#!/bin/bash
# abg1_cells.sh OUTDIR CAND_SHA BASE_SHA : the 336 b1 official binder grade (n=32 a condition) cut into lend-pool
# cells. One cell is 8 designs (~4.7 min: 8 s device open + ~29 s compile batch + 8 x ~25 s), which is what the .108
# lend terms allow and what a JapanFold recall can throw away. An arm's two cells write the SAME out dir, so
# runs.jsonl and b1/measure-s*/ accumulate exactly as one 16-batch run: run.py measures seed+10+i, so a chunk at
# --seed S+8 continues the arm at S without repeating a seed. Cells are named in ABBA promote order (g1..g8).
# Copy the result to .108:~/rfn/rfn-wh-fuse/pending/; tick.d/promote.sh keeps one of them queued at a time.
set -eu
D=${1:?outdir}; CAND=${2:?cand sha}; BASE=${3:?base sha}; mkdir -p "$D"
SPEC='$R/trees/t'$CAND'/perf/dsfix/fixtures/rfd4_S336.yaml'  # one spec file for both arms, from the cand tree
mk() {  # mk g<n> <arm> <tree-sha> <chunk> <seed>
cat > "$D/1-rfn-wh-fuse-abg1-$1-$2-c$4.sh" <<CELL
# rfn-wh-fuse: 336 b1 binder grade, arm $2 chunk $4 (8 designs, seeds $(($5 + 10))..$(($5 + 17))) on tree t$3
# mem: 24
# cap: 700
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
export TT_VISIBLE_DEVICES=\$CHIP
R=\$HOME/rfn/rfn-wh-fuse; T=\$R/trees/t$3; C=\$HOME/japanfold/cache
o=\$R/out/abg1/$2; cell=\$R/out/abg1-$1-$2-c$4
[ -f \$cell/ok ] && exit 0
mkdir -p \$o \$cell
# A recall leaves finished designs on disk; write_cif never overwrites, so an attempt resumes past them (never re-runs).
set -- \$(python3 \$R/cell_resume.py \$o $5 8 1); seed=\$1; left=\$2
[ "\$left" = 0 ] && { touch \$cell/ok; exit 0; }
TREE=\$T bash \$R/run_cell.sh \$CHIP \$cell/cell 480 -- \\
  env TT_BIO_CACHE=\$C BOLTZ_CACHE=\$C HF_HOME=\$C/huggingface \\
  python -c "import atexit, os, runpy, sys; from tt_bio import trimul_tail as TT; atexit.register(lambda: print('WHFUSE_STATS:', {'t2pk': getattr(TT, 'T2PK_STATS', None), 't2pk_why': dict(getattr(TT, 'T2PK_WHY', {})), 't2': getattr(TT, 'T2_STATS', None), 't1': getattr(TT, 'T1_STATS', None)}, flush=True)); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name='__main__')" \\
  \$T/perf/rfd4/fair/run.py --spec $SPEC --weights nvidia/RFD4-Proteina \\
    --out \$o --part wh --shared-box --max-foreign-cores 60 --batch 1 --batches \$left --max-attempts \$left --seed \$seed
r=\$?; [ \$r = 0 ] && { echo \$CHIP > \$o/chip-$1-c$4; touch \$cell/ok; }; exit \$r
CELL
}
mk g1 cand-a "$CAND" 0 1000
mk g2 base-a "$BASE" 0 1000
mk g3 base-b "$BASE" 0 1100
mk g4 cand-b "$CAND" 0 1100
mk g5 cand-a "$CAND" 1 1008
mk g6 base-a "$BASE" 1 1008
mk g7 base-b "$BASE" 1 1108
mk g8 cand-b "$CAND" 1 1108
ls "$D"
