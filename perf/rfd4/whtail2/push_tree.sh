#!/bin/bash
# push_tree.sh SHA... (BOX=ubuntu@172.16.102.108): export tt_bio/perf/tests at each SHA from git
# and rsync to BOX:~/rfn/rfn-wh-tail2/trees/t<sha10>.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
WT=$(git rev-parse --show-toplevel)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/rfn/rfn-wh-tail2/trees ~/rfn/rfn-wh-tail2/out"
for sha in "$@"; do
  s=$(git -C "$WT" rev-parse --short=10 "$sha")
  tmp=$(mktemp -d /tmp/whtail2-tree-XXXXXX); d=$tmp/t$s; mkdir -p "$d"
  paths=""; for p in tt_bio perf tests; do git -C "$WT" cat-file -e "$sha:$p" 2>/dev/null && paths="$paths $p"; done
  git -C "$WT" archive "$sha" $paths | tar -x -C "$d"
  echo "$s" > "$d/TREE_SHA"
  rsync -a --delete -e "ssh -o BatchMode=yes -o ConnectTimeout=10" "$d" "$BOX:rfn/rfn-wh-tail2/trees/"
  rm -rf "$tmp"
  echo "$(date -u +%FT%TZ) pushed t$s ($(echo $paths)) to $BOX"
done
