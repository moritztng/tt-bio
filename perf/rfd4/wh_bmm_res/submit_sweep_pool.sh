#!/bin/bash
# Submit ONE prio-1 .108/.103 lend-pool sweep job for rfn-wh-bmm-res (<= 1 queued/running job).
# Usage: bash perf/rfd4/wh_bmm_res/submit_sweep_pool.sh <sha10>
set -eu
SHA=${1:?sha10}
BOX=${BOX:-ubuntu@172.16.102.108}
ROW=rfn-wh-bmm-res

live=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$BOX" \
  "ls ~/spd/pool/queue/*-${ROW}-* 2>/dev/null || true; ps -ef | grep -E '${ROW}-sweep' | grep -v grep || true")
if [ -n "$live" ]; then
  echo "ABORT: $ROW already has a queued or running job on $BOX:" >&2
  echo "$live" >&2
  exit 1
fi

TMP=$(mktemp /tmp/1-${ROW}-sweep.XXXXXX.sh)
trap 'rm -f "$TMP"' EXIT
cat > "$TMP" <<EOF
# rfn-wh-bmm-res: WH 336 b4 bmm_res split-B sweep v1 + bitcheck, tree t$SHA
# mem: 16
# cap: 2400
[ -f ~/japanfold/env.sh ] && . ~/japanfold/env.sh > /dev/null 2>&1
R=\$HOME/rfn/$ROW
T=\$R/trees/t$SHA
[ -f "\$R/out/sweep_v1/ALL_DONE" ] && exit 0
TREE=\$T CHIP=\$CHIP bash "\$T/perf/rfd4/wh_bmm_res/run_sweep_pool.sh"
EOF
chmod +x "$TMP"
scp -o BatchMode=yes -o ConnectTimeout=10 "$TMP" "$BOX:spd/pool/queue/1-${ROW}-sweep.sh"
echo "$(date -u +%FT%TZ) queued 1-${ROW}-sweep.sh (tree t$SHA) on $BOX"
