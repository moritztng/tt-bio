#!/bin/bash
# Queue one lever's quality arm and its whole-design A/B in the same cells: each cell runs the
# lever and the base (the same tree, lever off) back to back on ONE chip, so s a design per arm
# is a same-chip pair and the lever's 32 designs are the n the RFD4 gate used.
#
#   submit_ab.sh <lever arm> <base arm> <tree dir on the box> "<width args>" <TT_BIO_LEVERS value>
#
# Two cells: `a` runs lever then base on seeds 1010-1013, `b` runs base then lever on 1110-1113,
# so the order is counterbalanced. Out dirs are <arm>-a and <arm>-b, the layout grade_wh.py reads.
# Arms run so far:
#   t1b8   / wb    t4f36fa9f73  "--batch 4 --lane-width 1"  +trimul_t1b8_near  (rfn-wh-bytes)
#   t1b8b4 / wbb4  t4f36fa9f73  "--batch 4"                 +trimul_t1b8_near
#   prc    / prb   t9dcd610461  "--batch 4 --lane-width 1"  +pair_recycle       (rfn-wh-rest)
#   prcb4  / prbb4 t9dcd610461  "--batch 4"                 +pair_recycle
#   prf    / pfb   t07f1f924f3  "--batch 4 --lane-width 1"  +pair_recycle  FAST=1 (the bfp8 pair stream)
#   prfb4  / pfbb4 t07f1f924f3  "--batch 4"                 +pair_recycle  FAST=1
#   stk    / stkb   tstk52f9693934 "--batch 4 --lane-width 1" +trimul_t1b8_near+pair_recycle (both, on main 9aba84cfd3)
#   stkb4  / stkbb4 tstk52f9693934 "--batch 4"                +trimul_t1b8_near+pair_recycle
#   stf    / stfb   tstk52f9693934 "--batch 4 --lane-width 1" +pair_recycle  FAST=1
#   stfb4  / stfbb4 tstk52f9693934 "--batch 4"                +pair_recycle  FAST=1
#   stk4t  / stkb4t tstk52f9693934 "--batch 4"                +trimul_t1b8_near+pair_recycle (stkb4 again for the wall: a recall split both cells across chips)
# FAST=1 runs both arms under the CLI's --fast: set_fast_mode(True) before the runner builds anything, so the
# trunk takes WH_FAST_LEVERS and a signed TT_BIO_LEVERS edits that set.
# BOX, CACHE and SPEC default to .108's (the weights cache and the reference tree's spec there).
# SIZE=<tokens> derives the spec from the 336 one on the box (binder length = tokens - 115, same target and
# conditions). PARTS=a BATCHES=2 makes a one-cell smoke of a shape: one cold and two warm batches an arm.
#   n512 / nb512     tstk52f9693934 "--batch 1" +trimul_t1b8_near SIZE=512 PARTS=a BATCHES=2 (rfn-land's shape smoke)
#   n448 / nb448     same, SIZE=448
#   n256b4 / nb256b4 tstk52f9693934 "--batch 4" +trimul_t1b8_near SIZE=256 PARTS=a BATCHES=2
#   n224b4 / nb224b4 same, SIZE=224
#   rpk{1,2} / rpkb{1,2}, rpn{1,2} / rpnb{1,2}, rpr{1,2} / rprb{1,2}  tstk52f9693934 "--batch 4" PARTS=b: both levers, +trimul_t1b8_near and
#   +pair_recycle alone, twice each on seeds 1110-1113, to see which repeats byte for byte (one stkb4 design did not)
#   rpc{2,3} / rpcb{2,3}  the same both-lever pair pinned with CHIPS=2 and CHIPS=3, the two chips whose runs differed (D-rfn-104)
#   rq01..rq20 / rqb01..rqb10  t414e47d8ce "--batch 4" PARTS=b ONLY=L or ONLY=B QNAME=5-rfn-grade2: the repeat set
#   that classifies the one 0.021 A event (D-rfn-115), 20 runs both levers on and 10 off, digests only
#   cnd / cndb  t8a65d2c452 "--batch 4" PARTS=b lever "" BLEV=-trimul_t1b8_near-pair_recycle: rfn-land's flip
#   candidate, where the two levers are ON by default, so the lever arm takes no TT_BIO_LEVERS (an empty value
#   is falsy in `model_levers`, which then uses the tree's own set) and the base arm signs them off.
# BLEV=<lever string> gives the base arm a TT_BIO_LEVERS of its own; unset, the base arm runs the tree's defaults.
# ONLY=L or ONLY=B runs one arm in the cell (no pair, so no timing claim).
# SUF=<tag> appends to the out-dir name (<arm>-b<tag>), for the same part run on a second box: the cell
# names stay distinct, grade_wh.py's CELL_BOX/CELL_REMOTE say where each one lives.
# CHIPS="<n ...>" pins the cell to those chips (the pool's `# chips:` line); unset, it takes the next lent chip.
# R=<dir under ~ on the box> overrides the out root (default spd/$ROW). PENDING=<local dir> writes the cells there
# instead of queueing them, for a row whose own promoter feeds a one-slot lend:
#   tmw / tmwb  rfn/rfn-wh-tokmm/trees/t9c5cbb596f "--batch 4" +tok_mm_wide ROW=rfn-wh-tokmm R=rfn/rfn-wh-tokmm/grade
#   QNAME=16-1-rfn-wh-tokmm-grade PENDING=~/.coworker/artifacts/rfn-wh-tokmm/pending (rfn-wh-tokmm, D-rfn-252 item 3)
# A sub-run is idempotent as in submit_wh.sh: it is skipped on `done`, else starts from an empty dir.
set -eu
larm=$1 barm=$2 tree=$3 width=$4 lev=$5
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=${ROW:-rfn-grade2}
QNAME=${QNAME:-1-rfn-a-grade2}
R=${R:-spd/$ROW}
CACHE=${CACHE:-/home/ubuntu/spd/bat-lever/cache}
SPEC=${SPEC:-/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml}
REF=$SPEC
if [ -n "${SIZE:-}" ]; then
  SPEC=/home/ubuntu/$R/specs/rfd4_S$SIZE.yaml
  ssh -o BatchMode=yes $BOX "mkdir -p ~/$R/specs && grep -q '\"221-221, ' $REF &&
    sed -e 's|\"221-221, |\"$((SIZE-115))-$((SIZE-115)), |' -e 's|input: \.\./\.\./|input: $(dirname $(dirname $(dirname $REF)))/|' $REF > $SPEC"
fi
BATCHES=${BATCHES:-4}
# A sub-run normally starts from an empty dir. RESUME=1 keeps it and passes --resume, so a cell the lender
# recalls mid-arm keeps the measure batches it already finished and the next attempt runs only the missing
# seeds: on a box whose chips go back to serving every few minutes, that is the difference between an arm
# that lands and one that restarts forever.
RM="rm -rf \$O"; RES=""
if [ "${RESUME:-}" = 1 ]; then RM=": keep \$O, --resume continues it"; RES=" --resume"; fi
PY=python
[ "${FAST:-}" = 1 ] && PY="python -c 'import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name=\"__main__\")'"

ssh -o BatchMode=yes $BOX "mkdir -p ~/$R/out ~/$R/leases
  ln -sfn ~/spd/spd-orchestrator/run_cell.sh ~/$R/run_cell.sh
  test -f $tree/perf/rfd4/fair/run.py && test -f $SPEC && test -d $CACHE/huggingface"

for part in a:1000:L:B b:1100:B:L; do
  IFS=: read -r p seed first second <<< "$part"
  case "${PARTS:-a b}" in *$p*) ;; *) continue ;; esac
  name=ab-$larm-$p${SUF:-}
  what="lever/base pair on one chip, order $first$second"
  [ -n "${ONLY:-}" ] && what="arm $ONLY alone, no pair, so no timing claim"
  cat > /tmp/$ROW-$name.sh <<CELL
# $ROW: RFD4 ${SIZE:-336} $what, $width, $lev, seed base $seed
# mem: 24
# cap: 2700
${CHIPS:+# chips: $CHIPS}
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
T=$tree
one() {  # one <L|B>
  if [ \$1 = L ]; then O=\$HOME/$R/out/$larm-$p${SUF:-}; LEV="TT_BIO_LEVERS=$lev"; else O=\$HOME/$R/out/$barm-$p${SUF:-}; LEV="${BLEV:+TT_BIO_LEVERS=$BLEV }TT_BIO_ROW=$ROW"; fi
  [ -f \$O/done ] && return 0
  $RM
  TREE=\$T bash \$HOME/$R/run_cell.sh \$CHIP \$O/cell 1300 -- \\
    env TT_BIO_CACHE=$CACHE BOLTZ_CACHE=$CACHE HF_HOME=$CACHE/huggingface \$LEV \\
    $PY \$T/perf/rfd4/fair/run.py --spec $SPEC --weights nvidia/RFD4-Proteina \\
      --out \$O --part wh --shared-box --max-foreign-cores 60 $width$RES \\
      --batches $BATCHES --max-attempts $BATCHES --seed $seed || exit \$?
  echo \$CHIP > \$O/chip
  touch \$O/done
}
${ONLY:+: }one $first
${ONLY:+: }one $second
${ONLY:+one $ONLY}
CELL
  if [ -n "${PENDING:-}" ]; then
    mv /tmp/$ROW-$name.sh "$PENDING/$QNAME-$name.sh"; echo "pending $PENDING/$QNAME-$name.sh"; continue
  fi
  scp -q /tmp/$ROW-$name.sh $BOX:/tmp/
  ssh -o BatchMode=yes $BOX "mv /tmp/$ROW-$name.sh ~/spd/pool/queue/$QNAME-$name.sh"
  echo "queued $QNAME-$name.sh"
done
