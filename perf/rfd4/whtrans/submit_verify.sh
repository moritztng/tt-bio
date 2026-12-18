#!/bin/bash
# Submit one prio-1 .108 verification job for rfn-wh-transition:
#   1. 336 b1 warm A/B (base, fast, lofi; 3 warm batches each) -> idle single-design G3 number
#   2. 352 b4 --fast (unpadded bfp8 z, WS_Z8 + WS_RES_X + WS_ACT8) A/B (base, lofi; 2 warm batches)
#   3. Shape crash/finiteness smokes with +pair_block_lofi (128 b8, 256 b4, 512 b1; 1 warm batch each)
#   4. Cross-chip determinism check at 336 b4 seed 1010 (+pair_block_fast, +pair_block_lofi; 1 warm batch)
#
# Usage: bash perf/rfd4/whtrans/submit_verify.sh [tree_dir_on_108]
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
TREE=${1:-/home/ubuntu/spd/rfn-wh-transition/trees/ta5b17224fa}
REF=/home/ubuntu/spd/rfn-grade/trees/t00d10f67a9/perf/dsfix/fixtures/rfd4_S336.yaml
CACHE=/home/ubuntu/spd/bat-lever/cache
R=spd/rfn-wh-transition

# Check lend cap: at most one queued+running prio-1 job for rfn-wh-transition
live=$(ssh -o BatchMode=yes "$BOX" "ls ~/spd/pool/queue/1-rfn-wh-transition-* 2>/dev/null || true; ps -ef | grep -E '1-rfn-wh-transition-' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: rfn-wh-transition already has a queued or running .108 job:" >&2
  echo "$live" >&2
  exit 1
fi

# Generate derived specs (128, 256, 352, 512) from rfd4_S336.yaml (binder = tok - 115)
ssh -o BatchMode=yes "$BOX" "mkdir -p ~/$R/specs ~/$R/out/ver
  for t in 128 256 352 512; do
    b=\$((t - 115))
    sed -e \"s|\\\"221-221, |\\\"\$b-\$b, |\" \
        -e \"s|input: \\.\\./\\.\\./|input: $(dirname $(dirname $(dirname $REF)))/|\" \
        $REF > ~/$R/specs/rfd4_S\$t.yaml
  done"

TMP=$(mktemp /tmp/1-rfn-wh-transition-ver.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-transition: 336 b1 A/B + 352 b4 --fast (WS_Z8) + shape smokes (128/256/512) + cross-chip digest check
# mem: 24
# cap: 2700
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
T=$TREE
R=$R
CACHE=$CACHE
S336=$REF

one() {  # one <tag> <spec> <batch> <batches> <lev> <seed> <mode:normal|fast>
  O=\$HOME/\$R/out/ver/\$1
  [ -f "\$O/done" ] && return 0
  rm -rf "\$O"
  if [ -n "\$5" ]; then LEV="TT_BIO_LEVERS=\$5"; else LEV="TT_BIO_ROW=rfn-wh-transition"; fi
  if [ "\$7" = "fast" ]; then
    TREE=\$T bash \$HOME/\$R/run_cell.sh \$CHIP "\$O/cell" 1200 -- \\
      env TT_BIO_CACHE=\$CACHE BOLTZ_CACHE=\$CACHE HF_HOME=\$CACHE/huggingface \$LEV \\
      python -c 'import os, runpy, sys; from tt_bio.tenstorrent import set_fast_mode; set_fast_mode(True); sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__")' \\
      "\$T/perf/rfd4/fair/run.py" --spec "\$2" --weights nvidia/RFD4-Proteina \\
      --out "\$O" --part wh --shared-box --max-foreign-cores 60 --batch "\$3" \\
      --batches "\$4" --max-attempts "\$4" --seed "\$6" || exit \$?
  else
    TREE=\$T bash \$HOME/\$R/run_cell.sh \$CHIP "\$O/cell" 1200 -- \\
      env TT_BIO_CACHE=\$CACHE BOLTZ_CACHE=\$CACHE HF_HOME=\$CACHE/huggingface \$LEV \\
      python "\$T/perf/rfd4/fair/run.py" --spec "\$2" --weights nvidia/RFD4-Proteina \\
      --out "\$O" --part wh --shared-box --max-foreign-cores 60 --batch "\$3" \\
      --batches "\$4" --max-attempts "\$4" --seed "\$6" || exit \$?
  fi
  echo "\$CHIP" > "\$O/chip"
  touch "\$O/done"
}

# 1. 336 b1 warm A/B (idle single-design G3 number)
one b1-base "\$S336" 1 3 "" 1000 normal
one b1-fast "\$S336" 1 3 +pair_block_fast 1000 normal
one b1-lofi "\$S336" 1 3 +pair_block_lofi 1000 normal

# 2. Cross-chip determinism check (336 b4 seed 1010 vs fast-a chip 27 / lofi-a chip 11)
one xchip-fast "\$S336" 4 1 +pair_block_fast 1000 normal
one xchip-lofi "\$S336" 4 1 +pair_block_lofi 1000 normal

# 3. Shape smokes with +pair_block_lofi (128 b8, 256 b4, 512 b1; shortest first)
one s128b8-lofi "\$HOME/\$R/specs/rfd4_S128.yaml" 8 1 +pair_block_lofi 1200 normal
one s256b4-lofi "\$HOME/\$R/specs/rfd4_S256.yaml" 4 1 +pair_block_lofi 1200 normal
one s512b1-lofi "\$HOME/\$R/specs/rfd4_S512.yaml" 1 1 +pair_block_lofi 1200 normal

# 4. 352 b4 --fast (unpadded bfp8 pair stream: WS_Z8 + WS_RES_X + WS_ACT8)
one f352-lofi "\$HOME/\$R/specs/rfd4_S352.yaml" 4 1 +pair_block_lofi 1000 fast
one f352-base "\$HOME/\$R/specs/rfd4_S352.yaml" 4 1 "" 1000 fast
EOF

chmod +x "$TMP"
scp -q "$TMP" "$BOX:/tmp/1-rfn-wh-transition-ver.sh"
ssh -o BatchMode=yes "$BOX" "mv /tmp/1-rfn-wh-transition-ver.sh ~/spd/pool/queue/1-rfn-wh-transition-ver.sh"
echo "submitted 1-rfn-wh-transition-ver.sh (tree=$TREE)"
