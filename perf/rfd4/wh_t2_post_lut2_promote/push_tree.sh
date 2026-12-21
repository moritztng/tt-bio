#!/bin/bash
# Push current worktree snapshot (tt_bio + perf) to .103 under ~/rfn/rfn-wh-t2-post-lut2-promote/trees/t<sha10>.
set -eu
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-t2-post-lut2-promote
SHA=$(git rev-parse --short=10 HEAD)
DEST="rfn/$ROW/trees/t$SHA"

PREV=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls -1dt ~/rfn/$ROW/trees/t* 2>/dev/null | grep -v '/t$SHA\$' | head -n 1 || true")
LINK=""
if [ -n "$PREV" ]; then
  LINK="--link-dest=$PREV"
fi

ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/$DEST"
rsync -az --delete $LINK \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
  tt_bio perf pyproject.toml \
  "$BOX:$DEST/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "echo '$SHA' > ~/$DEST/TREE_SHA"
echo "$SHA"
