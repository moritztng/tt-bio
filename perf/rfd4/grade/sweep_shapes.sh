#!/bin/bash
# rfn-grade2: a crash check of one tree over many shapes. One cold batch a shape, the tree's own lever set,
# no base arm and no timing: it answers "does every shape the new default levers reach run and give whole
# designs", which is what a default flip owes beyond the graded shape.
#
#   sweep_shapes.sh <tree dir on the box> <shape> [shape ...]
#
# A shape is `<tokens>:<width>` or `<tokens>:<width>:fast` (the CLI's --fast, so the bfp8 streams).
# Tokens, not buckets: the trunk pads to the next multiple of 32, and a padded call is the serving case
# (an unpadded one carries the bfp8 pair stream whatever the mode). Specs are derived from the 336
# fixture on the box, binder length = tokens - 115, same target and conditions.
# PER=<n> shapes a cell (default 4), QNAME the queue prefix, ROW the dir under ~/spd.
# A shape writes ~/spd/<row>/out/sw-<tokens>b<width>[f]/ with `rc` (the harness's) and, on rc 0, `done`.
# A cell is idempotent: a shape with `done` is skipped, so a cell that ran short is requeued as it was.
set -eu
tree=$1; shift
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=${ROW:-rfn-grade2}
QNAME=${QNAME:-1-rfn-b-grade2}
PER=${PER:-4}
R=spd/$ROW
CACHE=${CACHE:-/home/ubuntu/spd/bat-lever/cache}
REF=${REF:-/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml}
SEED=${SEED:-1200}

sizes=$(for s in "$@"; do echo "${s%%:*}"; done | sort -un | tr '\n' ' ')
ssh -o BatchMode=yes $BOX "mkdir -p ~/$R/out ~/$R/leases ~/$R/specs
  ln -sfn ~/spd/spd-orchestrator/run_cell.sh ~/$R/run_cell.sh
  for t in $sizes; do
    b=\$((t - 115))
    sed -e \"s|\\\"221-221, |\\\"\$b-\$b, |\" \
        -e \"s|input: \\.\\./\\.\\./|input: $(dirname $(dirname $(dirname $REF)))/|\" \
        $REF > ~/$R/specs/rfd4_S\$t.yaml
  done"

n=0 cell=0 body=
flush() {
  [ -n "$body" ] || return 0
  cell=$((cell + 1))
  name=$(printf 'sw%02d' $cell)
  { echo "# $ROW: RFD4 shape crash check, cell $name, tree $tree"
    echo "# mem: 24"
    echo "# cap: 2700"
    echo '[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1'
    echo "T=$tree"
    echo "$body"
  } > /tmp/$ROW-$name.sh
  scp -q /tmp/$ROW-$name.sh $BOX:/tmp/
  ssh -o BatchMode=yes $BOX "mv /tmp/$ROW-$name.sh ~/spd/pool/queue/$QNAME-$name.sh"
  echo "queued $QNAME-$name.sh:$(echo "$body" | grep -c '^O=')"
  body= n=0
}

for s in "$@"; do
  IFS=: read -r tok w mode <<< "$s"
  tag=sw-${tok}b$w; py=python; [ "${mode:-}" = fast ] && { tag=$tag"f"; py="python -c 'import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name=\"__main__\")'"; }
  body="$body
O=\$HOME/$R/out/$tag
if [ ! -f \$O/done ]; then
  rm -rf \$O
  TREE=\$T bash \$HOME/$R/run_cell.sh \$CHIP \$O/cell 2400 -- \\
    env TT_BIO_CACHE=$CACHE BOLTZ_CACHE=$CACHE HF_HOME=$CACHE/huggingface TT_BIO_ROW=$ROW \\
    $py \$T/perf/rfd4/fair/run.py --spec /home/ubuntu/$R/specs/rfd4_S$tok.yaml --weights nvidia/RFD4-Proteina \\
      --out \$O --part wh --shared-box --max-foreign-cores 60 --batch $w \\
      --batches 1 --max-attempts 1 --seed $SEED
  rc=\$?; echo \$rc > \$O/rc; echo \$CHIP > \$O/chip
  [ \$rc = 0 ] && touch \$O/done
fi"
  n=$((n + 1)); [ $n -ge $PER ] && flush
done
flush
