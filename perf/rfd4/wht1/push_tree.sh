#!/bin/bash
# push_tree.sh SHA... (BOX=ubuntu@172.16.102.108, ROW=rfn-wh-t1): export tt_bio + perf/{rfd4,dsfix} + every top-level perf
# module from git to BOX:~/rfn/$ROW/trees/t<sha10>. The top-level modules go as a group on purpose: a
# hand-kept list missed clocksample (screen died in 2 s) and then fairbox (run.py imports it), one file per attempt.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=${ROW:-rfn-wh-t1}
WT=$(git rev-parse --show-toplevel)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/rfn/$ROW/trees ~/rfn/$ROW/out"
for sha in "$@"; do
  s=$(git -C "$WT" rev-parse --short=10 "$sha")
  tmp=$(mktemp -d /tmp/wht1-tree-XXXXXX); d=$tmp/t$s; mkdir -p "$d"
  mods=$(git -C "$WT" ls-tree --name-only "$sha" perf/ | grep '\.py$' || true)
  paths=""; for p in tt_bio perf/rfd4 perf/dsfix $mods; do git -C "$WT" cat-file -e "$sha:$p" 2>/dev/null && paths="$paths $p"; done
  git -C "$WT" archive "$sha" $paths | tar -x -C "$d"
  echo "$s" > "$d/TREE_SHA"
  rsync -az --delete -e "ssh -o BatchMode=yes -o ConnectTimeout=10" "$d" "$BOX:rfn/$ROW/trees/"
  rm -rf "$tmp"
  echo "$(date -u +%FT%TZ) pushed t$s ($paths) to $BOX"
done
