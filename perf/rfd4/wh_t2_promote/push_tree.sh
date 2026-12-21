#!/bin/bash
# Push current worktree snapshot (tt_bio + perf) to .108 under ~/rfn/rfn-wh-t2-promote/trees/t<sha10>.
set -eu
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=rfn-wh-t2-promote
SHA=$(git rev-parse --short=10 HEAD)
DEST="rfn/$ROW/trees/t$SHA"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/$DEST"
rsync -az --delete \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
  tt_bio perf pyproject.toml \
  "$BOX:$DEST/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "echo '$SHA' > ~/$DEST/TREE_SHA"
echo "$SHA"
