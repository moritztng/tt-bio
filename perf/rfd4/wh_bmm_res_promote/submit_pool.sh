#!/bin/bash
# Submit ONE prio-1 .103/.108 lend-pool verification job for rfn-wh-bmm-res-promote (<= 1 queued/running job).
# Usage: bash perf/rfd4/wh_bmm_res_promote/submit_pool.sh <sha10>
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.103}
ROW=rfn-wh-bmm-res-promote

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-verify' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-verify.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-bmm-res-promote: WH 62-lever default smokes + 336 b4/b1 digest check, tree t$SHA
# mem: 24
# cap: 2400
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/verify/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_bmm_res_promote/run_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-verify.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-verify.sh (tree t$SHA) on $BOX"
