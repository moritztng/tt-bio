#!/bin/bash
# rfn-wh-token (G3): generate Wave v6 trunk check + whole-design counterbalanced ABBA + verify cells.
# Usage: ab_cells.sh OUTDIR CAND_SHA BASE_SHA
# All cells are restartable per sub-arm (`done` marker), sample AICLK during each run via run_cell.sh,
# and touch $R/out/<cell>/ok only when the full cell completes cleanly.
set -eu
D=${1:?outdir}; CAND=${2:?cand_sha}; BASE=${3:?base_sha}
mkdir -p "$D"; cd "$D"

LEV="+tok_exact_clean,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_cond_bcast,+tok_min_mm"

cat > "1-rfn-wh-token-c14_v6.sh" <<CELL
# rfn-wh-token: G3 Wave v6 trunk check (Transition tok_min_mm + zero-reshape) at 336 b4 & 128 b8 on $CAND
# mem: 40
# cap: 360
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-token; T=\$R/trees/t$CAND; P=\$HOME/spd/bat-lever; o=\$R/out/c14_v6
[ -f \$o/ok ] && exit 0
mkdir -p \$o
if [ ! -f \$o/done_336 ]; then
  rm -rf \$o/cell_336
  TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell_336 220 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtok2/diag_and_ab.py --mode ab --n 352 --real 336 --batch 4 --depth 3 --reps 3 --row-const-cond --arms base_start,clean_v4,clean_v5,base_end --weights nvidia/RFD4-Proteina --out \$o/result_336b4.json" || exit \$?
  touch \$o/done_336
fi
if [ ! -f \$o/done_128 ]; then
  rm -rf \$o/cell_128
  TREE=\$T bash \$R/run_cell.sh \$CHIP \$o/cell_128 160 -- bash -c "cd \$o && TT_BIO_CACHE=\$P/cache BOLTZ_CACHE=\$P/cache HF_HOME=\$P/cache/huggingface PYTHONPATH=\$T:\$T/perf python \$T/perf/rfd4/whtok2/diag_and_ab.py --mode ab --n 128 --real 128 --batch 8 --depth 3 --reps 4 --row-const-cond --arms base_start,clean_v4,clean_v5,base_end --weights nvidia/RFD4-Proteina --out \$o/result_128b8.json" || exit \$?
  touch \$o/done_128
fi
touch \$o/ok
CELL

mk_ab() {  # name seed first second
  local name=$1 seed=$2 first=$3 second=$4 part=${1#ab336}
cat > "1-rfn-wh-token-$name.sh" <<CELL
# rfn-wh-token: G3 whole-design 336 b4 counterbalanced ABBA part $part ($CAND vs main $BASE, order $first$second, seed $seed)
# mem: 24
# cap: 2700
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-token; TC=\$R/trees/t$CAND; TB=\$R/trees/t$BASE
CACHE=/home/ubuntu/japanfold/cache; [ -d "\$CACHE" ] || CACHE=/home/ubuntu/spd/bat-lever/cache
SPEC=\$TC/perf/dsfix/fixtures/rfd4_S336.yaml
OUT=\$R/out/$name
[ -f \$OUT/ok ] && exit 0
mkdir -p \$OUT
one() {
  local kind=\$1
  if [ "\$kind" = C ]; then
    local O=\$OUT/cand-$part; local T=\$TC; local LEV="TT_BIO_LEVERS=$LEV"
  else
    local O=\$OUT/base-$part; local T=\$TB; local LEV="TT_BIO_ROW=rfn-wh-token"
  fi
  [ -f \$O/done ] && return 0
  rm -rf \$O; mkdir -p \$O
  TREE=\$T bash \$R/run_cell.sh \$CHIP \$O/cell 1300 -- \\
    env TT_BIO_CACHE=\$CACHE BOLTZ_CACHE=\$CACHE HF_HOME=\$CACHE/huggingface \$LEV \\
    python \$T/perf/rfd4/fair/run.py --spec \$SPEC --weights nvidia/RFD4-Proteina \\
      --out \$O --part wh --shared-box --max-foreign-cores 60 --batch 4 \\
      --batches 4 --max-attempts 4 --seed $seed || exit \$?
  echo \$CHIP > \$O/chip
  touch \$O/done
}
one $first
one $second
touch \$OUT/ok
CELL
}

mk_ab ab336a 1000 C B
mk_ab ab336b 1100 B C

cat > "1-rfn-wh-token-ver.sh" <<CELL
# rfn-wh-token: G3 verification suite (128 b8 A/B, 336 b1 A/B, 336 b4 --fast A/B, 256 b4 & 512 b1 smokes, xchip)
# mem: 24
# cap: 2700
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/rfn-wh-token; TC=\$R/trees/t$CAND; TB=\$R/trees/t$BASE
CACHE=/home/ubuntu/japanfold/cache; [ -d "\$CACHE" ] || CACHE=/home/ubuntu/spd/bat-lever/cache
SPEC336=\$TC/perf/dsfix/fixtures/rfd4_S336.yaml
OUT=\$R/out/ver
[ -f \$OUT/ok ] && exit 0
mkdir -p \$OUT \$R/specs
mk_spec() {
  local sz=\$1; local frozen=/home/ubuntu/spd/rfd4-wh/inputs/pdl1-\${sz}.yaml
  if [ -f "\$frozen" ]; then echo "\$frozen"; return 0; fi
  local dst=\$R/specs/rfd4_S\${sz}.yaml
  sed -e "s|\"221-221, |\"\$((sz-115))-\$((sz-115)), |" \\
      -e "s|input: \.\./\.\./|input: \$TC/perf/|" "\$SPEC336" > "\$dst"
  echo "\$dst"
}
SPEC128=\$(mk_spec 128)
SPEC256=\$(mk_spec 256)
SPEC512=\$(mk_spec 512)
run_one() {  # tag kind spec batch batches seed fast cap_s
  local tag=\$1 kind=\$2 spec=\$3 batch=\$4 batches=\$5 seed=\$6 fast=\$7 cap_s=\$8
  local O=\$OUT/\$tag
  [ -f \$O/done ] && return 0
  rm -rf \$O; mkdir -p \$O
  local T=\$TB LEV="TT_BIO_ROW=rfn-wh-token"
  if [ "\$kind" = C ]; then T=\$TC; LEV="TT_BIO_LEVERS=$LEV"; fi
  if [ "\$fast" = 1 ]; then
    TREE=\$T bash \$R/run_cell.sh \$CHIP \$O/cell \$cap_s -- \\
      env TT_BIO_CACHE=\$CACHE BOLTZ_CACHE=\$CACHE HF_HOME=\$CACHE/huggingface \$LEV \\
      python -c 'import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__")' \\
      \$T/perf/rfd4/fair/run.py --spec \$spec --weights nvidia/RFD4-Proteina \\
        --out \$O --part wh --shared-box --max-foreign-cores 60 --batch \$batch \\
        --batches \$batches --max-attempts \$batches --seed \$seed || exit \$?
  else
    TREE=\$T bash \$R/run_cell.sh \$CHIP \$O/cell \$cap_s -- \\
      env TT_BIO_CACHE=\$CACHE BOLTZ_CACHE=\$CACHE HF_HOME=\$CACHE/huggingface \$LEV \\
      python \$T/perf/rfd4/fair/run.py --spec \$spec --weights nvidia/RFD4-Proteina \\
        --out \$O --part wh --shared-box --max-foreign-cores 60 --batch \$batch \\
        --batches \$batches --max-attempts \$batches --seed \$seed || exit \$?
  fi
  echo \$CHIP > \$O/chip
  touch \$O/done
}
# 1. 128 b8 paired A/B (3 warm batches = 24 designs/arm)
run_one s128b8-cand C "\$SPEC128" 8 3 1000 0 420
run_one s128b8-base B "\$SPEC128" 8 3 1000 0 420
# 2. 336 b1 paired A/B (3 warm batches)
run_one s336b1-cand C "\$SPEC336" 1 3 1000 0 420
run_one s336b1-base B "\$SPEC336" 1 3 1000 0 420
# 3. 336 b4 --fast paired A/B (2 warm batches)
run_one f336b4-cand C "\$SPEC336" 4 2 1000 1 600
run_one f336b4-base B "\$SPEC336" 4 2 1000 1 600
# 4. 256 b4 & 512 b1 shape/finiteness smokes (2 warm batches)
run_one s256b4-cand C "\$SPEC256" 4 2 1000 0 480
run_one s512b1-cand C "\$SPEC512" 1 2 1000 0 480
# 5. Cross-chip determinism (336 b4 seed 1010 vs ab336a/cand-a)
run_one xchip-cand  C "\$SPEC336" 4 1 1000 0 360
touch \$OUT/ok
CELL

chmod +x 1-rfn-wh-token-*.sh
