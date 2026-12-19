#!/bin/bash
# push_tree.sh SHA... (BOX=ubuntu@172.16.102.108): export tt_bio + minimal perf/tests at each SHA from git
# and rsync -az to BOX:~/rfn/rfn-wh-tail2/trees/t<sha10>.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
WT=$(git rev-parse --show-toplevel)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/rfn/rfn-wh-tail2/trees ~/rfn/rfn-wh-tail2/out"
for sha in "$@"; do
  s=$(git -C "$WT" rev-parse --short=10 "$sha")
  tmp=$(mktemp -d /tmp/whtail2-tree-XXXXXX); d=$tmp/t$s; mkdir -p "$d"
  want="tt_bio perf/__init__.py perf/clocksample.py perf/fairbox.py perf/rfd4/whtail2 perf/rfd4/fair perf/rfd4/e2e perf/dsfix/fixtures perf/rfd4/cond/inputs perf/rfd4/quality.py perf/rfd4/geometry.py perf/rfd4/metrics.py perf/rfd4/stats.py perf/rfd4/rebind.py tests/rfd4_reference.py tests/test_rfd4_trunk_parity.py tests/test_rfd4_wh_fuse.py"
  paths=""
  for p in $want; do git -C "$WT" cat-file -e "$sha:$p" 2>/dev/null && paths="$paths $p"; done
  git -C "$WT" archive "$sha" $paths | tar -x -C "$d"
  echo "$s" > "$d/TREE_SHA"
  # every structure a shipped fixture names must resolve inside the exported tree (5o45 was missing on 12-19)
  for y in "$d"/perf/dsfix/fixtures/*.yaml; do
    for i in $(sed -n 's/^ *input: *//p' "$y"); do
      [ -f "$(dirname "$y")/$i" ] || { echo "push_tree: $y names $i, not in the export" >&2; exit 1; }
    done
  done
  rsync -az --delete -e "ssh -o BatchMode=yes -o ConnectTimeout=10" "$d" "$BOX:rfn/rfn-wh-tail2/trees/"
  rm -rf "$tmp"
  echo "$(date -u +%FT%TZ) pushed t$s to $BOX"
done
