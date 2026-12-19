#!/bin/bash
# push_tree.sh SHA...  (BOX=ubuntu@<box>): export tt_bio/perf/tests at each SHA straight out of git and rsync it to
# BOX:~/rfn/rfn-wh-tokmm/trees/t<sha10>, so a lend-pool cell can run that exact tree on a box that never had it.
# git archive, not a copy of the worktree: no __pycache__, no stray edits, and TREE_SHA is what run_cell.sh logs.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
# Where the trees live on that box. .108 lends under ~/rfn, .107 under ~/spd; the pool cell names the same path.
TREES=${TREES:-rfn/rfn-wh-tokmm/trees}
WT=$(git rev-parse --show-toplevel)
# Warn (never gate) on a harness calling a tt_bio or ttnn symbol that does not exist: a card-free host cannot
# import ttnn, so that mistake otherwise surfaces only once the cell holds a chip.
python3 -I "$WT/perf/rfd4/whtokmm/check_api.py" "$WT"/perf/rfd4/whtokmm/*.py || true
for sha in "$@"; do
  s=$(git -C "$WT" rev-parse --short=10 "$sha")
  tmp=$(mktemp -d /tmp/whtokmm-tree-XXXXXX); d=$tmp/t$s; mkdir -p "$d"
  paths=""; for p in tt_bio perf tests; do git -C "$WT" cat-file -e "$sha:$p" 2>/dev/null && paths="$paths $p"; done
  git -C "$WT" archive "$sha" $paths | tar -x -C "$d"
  echo "$s" > "$d/TREE_SHA"
  rsync -a --delete -e "ssh -o BatchMode=yes -o ConnectTimeout=10" "$d" "$BOX:$TREES/"
  rm -rf "$tmp"
  # ttnn half of the same check, on the box itself: importing ttnn there opens no device.
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh >/dev/null 2>&1; \
    cd ~/$TREES/t$s && timeout 120 python perf/rfd4/whtokmm/check_api.py --ttnn perf/rfd4/whtokmm/*.py" || true
  echo "$(date -u +%FT%TZ) pushed t$s ($(echo $paths)) to $BOX"
done
