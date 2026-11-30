#!/bin/bash
# Stage one sha's tt_bio + perf/rfd4 + the top-level perf/*.py on a box as ~/spd/<row>/trees/t<sha12>,
# then prove the staged tt_bio is the sha's: every file's md5 is compared against `git cat-file` of the
# same path, and the script exits non-zero on any difference or on a missing or extra file. A digest read
# only stands in for a sha once this has printed OK.
#
#   stage_tree.sh <sha> [box] [row]
#
# Run from the worktree. BOX defaults to .108, ROW to rfn-grade2. Prints the tree dir on the box.
set -eu
SHA=$(git rev-parse "$1")
S=${SHA:0:10}
BOX=${2:-${BOX:-ubuntu@172.16.102.108}}
ROW=${3:-${ROW:-rfn-grade2}}
T=spd/$ROW/trees/t$S

ssh -o BatchMode=yes "$BOX" "rm -rf ~/$T && mkdir -p ~/$T"
git archive "$SHA" tt_bio perf/rfd4 perf/__init__.py perf/clocksample.py perf/fairbox.py perf/refpath.py |
  ssh -o BatchMode=yes "$BOX" "tar -x -C ~/$T"
echo "$SHA" | ssh -o BatchMode=yes "$BOX" "cat > ~/$T/TREE_SHA"

# Both sides list and hash in the same C collation, file by file, so a reordering cannot hide a difference.
git ls-tree -r --name-only "$SHA" tt_bio | LC_ALL=C sort > /tmp/$ROW-$S.files
while read -r f; do git show "$SHA:$f" | md5sum | cut -d' ' -f1; done < /tmp/$ROW-$S.files > /tmp/$ROW-$S.local
ssh -o BatchMode=yes "$BOX" "cd ~/$T && find tt_bio -type f ! -name '*.pyc' | LC_ALL=C sort" > /tmp/$ROW-$S.rfiles
ssh -o BatchMode=yes "$BOX" "cd ~/$T && find tt_bio -type f ! -name '*.pyc' | LC_ALL=C sort |
  xargs md5sum | cut -d' ' -f1" > /tmp/$ROW-$S.remote

diff -q /tmp/$ROW-$S.files /tmp/$ROW-$S.rfiles || { echo "FILE LIST DIFFERS"; exit 2; }
diff -q /tmp/$ROW-$S.local /tmp/$ROW-$S.remote || { echo "MD5 DIFFERS"; exit 3; }
echo "OK $SHA  $(wc -l < /tmp/$ROW-$S.files) tt_bio files md5-equal  ~/$T"
