#!/bin/bash
# Push current worktree snapshot (tt_bio, perf, tests, pyproject.toml) to .103 or .108.
set -eu
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-bmm-res-promote
SHA=$(git rev-parse --short=10 HEAD)
DEST="rfn/$ROW/trees/t$SHA"

ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "mkdir -p ~/$DEST"
rsync -az --delete \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache' \
  tt_bio perf tests pyproject.toml \
  "$BOX:$DEST/"
ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" "echo '$SHA' > ~/$DEST/TREE_SHA"
echo "$SHA"
